#include <cmath>
//
// Helper functions
//

template < uint32_t __FPDATA_WL__ >
long long int saturate(long long int res)
{
    bool sign = (res < 0);

    if (!sign) {
    	if (res >= (long long int) (1ULL << __FPDATA_WL__)) {
    	    // saturate
    	    res = ((1ULL << (__FPDATA_WL__ - 1)) - 1);
    	}
    } else {
    	if ((-res) >= (long long int) (1ULL << __FPDATA_WL__)) {
    	    // saturate
    	    res = ((1ULL << (__FPDATA_WL__ - 1)));
    	}
    }

    return res;
}

template < uint32_t __FPDATA_WL__ >
int add_fixed(int a, int b)
{
    long long int _a = a;
    long long int _b = b;

    long long int res = _a + _b;

    return (int) saturate<__FPDATA_WL__>(res);
}

template < uint32_t __FPDATA_WL__, uint32_t __FPDATA_FL__, uint32_t __W_FPDATA_FL__ >
int mul_fixed(int a, int b)
{
    long long int res;
    long long int _a = a;
    long long int _b = b;

    if (__FPDATA_FL__ > __W_FPDATA_FL__) {

    _b = _b << (long long int) (__FPDATA_FL__ - __W_FPDATA_FL__);
    res = (_a * _b) >> (long long int) __FPDATA_FL__;

    } else if (__FPDATA_FL__ < __W_FPDATA_FL__) {

    _a = _a << (long long int) (__W_FPDATA_FL__ - __FPDATA_FL__);
    res = (_a * _b) >> (long long int) (__W_FPDATA_FL__ + (__W_FPDATA_FL__ - __FPDATA_FL__));

    } else {

    res = (_a * _b) >> (long long int) __FPDATA_FL__;

    }

    return (int) saturate<__FPDATA_WL__>(res);
}

template <uint32_t __FPDATA_FL__ >
static inline float fixed_to_float(long long int value)
{
    double f = (double) value / (double) (1 << __FPDATA_FL__);
    return (float) f;
}

template <uint32_t __W_FPDATA_FL__ >
static inline float fixed_to_float_weights(long long int value)
{
    double f = (double) value / (double) (1 << __W_FPDATA_FL__);
    return (float) f;
}

template <uint32_t __FPDATA_FL__ , uint32_t __FPDATA_WL__>
static inline int float_to_fixed(float value)
{
    double f = (double) value * (double) (1 << __FPDATA_FL__);
    f = round(f);
    long long int r = (long long int) f;

    return (int) saturate<__FPDATA_WL__>(r);
}

template <uint32_t __W_FPDATA_FL__, uint32_t __W_FPDATA_WL__ >
static inline int float_to_fixed_weights(float value)
{
    double f = (double) value * (double) (1 << __W_FPDATA_FL__);
    f = round(f);
    long long int r = (long long int) f;

    return (int) saturate<__W_FPDATA_WL__>(r);
}