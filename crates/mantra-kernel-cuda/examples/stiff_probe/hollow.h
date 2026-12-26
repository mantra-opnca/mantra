/* The stand-in for `math.h` in the hollow kernel: a number of eight bytes whose arithmetic is one or
 * two integer operations, so that a run costs what the solver costs beside its floating point. */
#define FN static __device__
#define FN_CALLED static __device__ __noinline__
typedef double real;
struct Hollow {
    long long b;
    __device__ Hollow() {}
    __device__ Hollow(real x) : b(__double_as_longlong(x)) {}
};
#define HOLLOW_OP(op, how) \
    FN __forceinline__ Hollow operator op(Hollow x, Hollow y) { Hollow z; z.b = how; return z; }
HOLLOW_OP(+, x.b + y.b)
HOLLOW_OP(-, x.b - y.b)
HOLLOW_OP(*, x.b ^ y.b)
HOLLOW_OP(/, x.b ^ (y.b + 0x5bd1e995LL))
FN __forceinline__ Hollow operator-(Hollow x) { x.b = ~x.b; return x; }
FN __forceinline__ Hollow &operator+=(Hollow &x, Hollow y) { x.b += y.b; return x; }
FN __forceinline__ int operator<(Hollow x, Hollow y) { return x.b < y.b; }
FN __forceinline__ int operator>(Hollow x, Hollow y) { return x.b > y.b; }
FN __forceinline__ int operator>=(Hollow x, Hollow y) { return x.b >= y.b; }
FN __forceinline__ int operator<=(Hollow x, Hollow y) { return x.b <= y.b; }
FN __forceinline__ int operator==(Hollow x, Hollow y) { return x.b == y.b; }
FN __forceinline__ int operator!=(Hollow x, Hollow y) { return x.b != y.b; }
#define double Hollow
FN __forceinline__ double m_abs(double x) { x.b &= 0x7fffffffffffffffLL; return x; }
FN __forceinline__ int m_finite(double x) { return x.b != 0x7ff0000000000001LL; }
FN __forceinline__ int m_positive_zero(double x) { return x.b == 0; }
FN_CALLED double m_exp(double x) { x.b ^= x.b >> 7; x.b += x.b << 9; return x; }
FN_CALLED double m_ln(double x) { x.b ^= x.b >> 11; x.b += x.b << 5; return x; }
FN double sqrt(double x) { x.b ^= x.b >> 3; return x; }
