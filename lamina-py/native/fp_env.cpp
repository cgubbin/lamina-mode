// Foreign boundary: establish IEEE controls before entering ordinary Rust.
#define Py_LIMITED_API 0x030A0000
#include <Python.h>
#include <stdint.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#elif !defined(__aarch64__)
#error "Floating-point isolation requires a qualified architecture implementation"
#endif

class IeeeScope {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned saved;
public:
    IeeeScope() noexcept : saved(_mm_getcsr()) { _mm_setcsr(0x1f80); }
    ~IeeeScope() noexcept { _mm_setcsr(saved); }
#else
    uint64_t control, status;
public:
    IeeeScope() noexcept {
        asm volatile("mrs %0, fpcr\n mrs %1, fpsr" : "=r"(control), "=r"(status));
        uint64_t zero = 0;
        asm volatile("msr fpcr, %0\n msr fpsr, %0\n isb" :: "r"(zero) : "memory");
    }
    ~IeeeScope() noexcept {
        asm volatile("msr fpcr, %0\n msr fpsr, %1\n isb" :: "r"(control), "r"(status) : "memory");
    }
#endif
    IeeeScope(const IeeeScope&) = delete;
    IeeeScope& operator=(const IeeeScope&) = delete;
};

static PyObject* with_ieee(PyObject*, PyObject* args) {
    IeeeScope scope;
    PyObject *callable, *positional, *keywords;
    if (!PyArg_ParseTuple(args, "OOO:_with_ieee", &callable, &positional, &keywords)) return nullptr;
    if (!PyCallable_Check(callable) || !PyTuple_Check(positional)
        || (keywords != Py_None && !PyDict_Check(keywords))) {
        PyErr_SetString(PyExc_TypeError, "expected a callable, positional tuple and keyword dictionary or None");
        return nullptr;
    }
    return PyObject_Call(callable, positional, keywords == Py_None ? nullptr : keywords);
}
static PyMethodDef helpers[] = {
    {"_with_ieee", with_ieee, METH_VARARGS, "Private scoped native IEEE call boundary."},
    {nullptr, nullptr, 0, nullptr}
};

// Preserve PyO3's multiphase initialisation and stable ABI. Its execution
// callback must also enter through the guard, after PyInit has returned.
extern "C" PyObject* PyInit__rust_native();
static int (*original_exec)(PyObject*) = nullptr;
static PyObject* (*original_create)(PyObject*, PyModuleDef*) = nullptr;
static int guarded_exec(PyObject* module) {
    IeeeScope scope;
    int result = original_exec(module);
    if (result < 0) return result;
    return PyModule_AddFunctions(module, helpers);
}
static PyObject* guarded_create(PyObject* spec, PyModuleDef* definition) {
    IeeeScope scope;
    return original_create(spec, definition);
}
static PyModuleDef_Slot guarded_slots[16];
static PyModuleDef guarded_definition = {PyModuleDef_HEAD_INIT, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr};
extern "C" PyObject* lamina_fp_init() {
    IeeeScope scope;
    PyObject* result = PyInit__rust_native();
    if (!result) return nullptr;
    if (!PyObject_TypeCheck(result, &PyModuleDef_Type)) {
        PyErr_SetString(PyExc_ImportError, "unsupported native module initialisation protocol");
        return nullptr;
    }
    PyModuleDef* source = reinterpret_cast<PyModuleDef*>(result);
    guarded_definition.m_name = "_native";
    guarded_definition.m_doc = source->m_doc;
    guarded_definition.m_size = source->m_size;
    guarded_definition.m_methods = source->m_methods;
    guarded_definition.m_traverse = source->m_traverse;
    guarded_definition.m_clear = source->m_clear;
    guarded_definition.m_free = source->m_free;
    if (!source->m_slots) {
        PyErr_SetString(PyExc_ImportError, "native module requires multiphase initialisation");
        return nullptr;
    }
    unsigned i = 0;
    for (; source->m_slots[i].slot; ++i) {
        if (i + 1 >= sizeof(guarded_slots) / sizeof(guarded_slots[0])) {
            PyErr_SetString(PyExc_ImportError, "native module slot capacity exceeded");
            return nullptr;
        }
        guarded_slots[i] = source->m_slots[i];
        if (guarded_slots[i].slot == Py_mod_exec) {
            original_exec = reinterpret_cast<int (*)(PyObject*)>(guarded_slots[i].value);
            guarded_slots[i].value = reinterpret_cast<void*>(guarded_exec);
        } else if (guarded_slots[i].slot == Py_mod_create) {
            original_create = reinterpret_cast<PyObject* (*)(PyObject*, PyModuleDef*)>(guarded_slots[i].value);
            guarded_slots[i].value = reinterpret_cast<void*>(guarded_create);
        }
    }
    guarded_slots[i] = {0, nullptr};
    guarded_definition.m_slots = guarded_slots;
    if (!original_exec) {
        PyErr_SetString(PyExc_ImportError, "native module has no execution callback");
        return nullptr;
    }
    return PyModuleDef_Init(&guarded_definition);
}
