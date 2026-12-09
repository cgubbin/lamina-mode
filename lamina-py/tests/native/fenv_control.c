#include <xmmintrin.h>
#include <stdint.h>
uint32_t fenv_get(void) { return _mm_getcsr(); }
void fenv_set(uint32_t mode) { _mm_setcsr(mode); }
double unguarded_product(double x, double y) { volatile double a=x,b=y; return a*b; }
