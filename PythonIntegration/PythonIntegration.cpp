
#include <python.h>
#include <windows.h>
#include <CuVecDefinition.h>
#include <String>
#include <numpy/arrayobject.h>

VectorAddFunc pVectorAdd = NULL;

static PyObject* pyNpVectorAdd(PyObject* self, PyObject* args)
{
	PyArrayObject *Py_A, *Py_B, *Py_C;
	int N;

	if (!PyArg_ParseTuple(args, "OOOi", &Py_A, &Py_B, &Py_C, &N))
	{
		PyErr_SetString(PyExc_ValueError, "Could Not Fetch Params");
		return NULL;
	}
	int* a_ptr = (int*)PyArray_DATA(Py_A);
	int* b_ptr = (int*)PyArray_DATA(Py_B);
	int* c_ptr = (int*)PyArray_DATA(Py_C);

	pVectorAdd(a_ptr, b_ptr, c_ptr, N);

	Py_RETURN_NONE;
}

static PyObject* pyVectorAdd(PyObject* self, PyObject* args)
{
	PyObject *Py_A, *Py_B;
	int N;
	if (!PyArg_ParseTuple(args, "OOi", &Py_A, &Py_B, &N))
	{
		PyErr_SetString(PyExc_ValueError, "Could not Fetch Params");
		return NULL;
	}

	if (N <= 0)
	{
		PyErr_SetString(PyExc_ValueError, "Array size N must be greater than 0");
		return NULL;
	}

	size_t Size = N * sizeof(int);
	int *a = (int*)malloc(Size);
	int *b = (int*)malloc(Size);
	int *c = (int*)malloc(Size);

	if (a == NULL || b == NULL || c == NULL)
	{
		if (a) free(a);
		if (b) free(b);
		if (c) free(c);

		PyErr_SetString(PyExc_MemoryError, "Failed to allocate memory for arrays");
		return NULL;
	}

	for (int i{ 0 }; i < N; i++)
	{
		a[i] = (int)PyLong_AsLong(PyList_GetItem(Py_A, i));
		b[i] = (int)PyLong_AsLong(PyList_GetItem(Py_B, i));
	}

	pVectorAdd(a, b, c, N);
	
	PyObject* Result = PyList_New(N);

	for (int i{ 0 }; i < N; i++)
	{
		PyList_SetItem(Result, i, PyLong_FromLong(c[i]));
	}
	free(a);
	free(b);
	free(c);
	return Result;
}

static PyMethodDef VectorMethods[] = {
	{"vectorAdd", pyVectorAdd, METH_VARARGS, "Perform vector addition using CUDA"},
	{"npVectorAdd", pyNpVectorAdd, METH_VARARGS, "Numpy Compatible Perform vector addition using CUDA"},
	{NULL, NULL, 0, NULL}
};

static struct PyModuleDef vectoraddmodule = {
	PyModuleDef_HEAD_INIT,
	"CuVector",
	NULL,
	-1,
	VectorMethods
};

PyMODINIT_FUNC PyInit_CuVector(void)
{
	std::string DllPath = std::string(SOLUTION_DIR) + "x64/DLLExport/CudaPythonDLL.dll";
	HMODULE handle = LoadLibraryA(DllPath.c_str());

	if (!handle)
	{
		PyErr_SetString(PyExc_ImportError, "Could not load CudaPythonDLL.dll");
		return NULL;
	}
	pVectorAdd = (VectorAddFunc)GetProcAddress(handle, "VectorAdd");

	if (!pVectorAdd)
	{
		PyErr_SetString(PyExc_ImportError, "Could Not Find VectorAdd in CudaPythonDLL.dll");
		FreeLibrary(handle);
		return NULL;
	}

	import_array();
	return PyModule_Create(&vectoraddmodule);
}