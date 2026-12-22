"""Integer-only numerical oracle. Operands and results are IEEE bit patterns.

Every finite binary32 value is an integer multiple of 2**-149. Products
therefore fit on a 2**-298 grid, including the low bits normally lost by
evaluating an FMA in binary64. Round only at the specified instruction boundary.
"""

from math import isqrt

SIGN = 0x80000000
MAG = SIGN - 1
INF = 0x7F800000
NAN = 0x7FC00000
ONE = 0x3F800000


def _units(bits):
    exponent = (bits & MAG) >> 23
    significand = bits & 0x7FFFFF
    if exponent:
        significand = (significand | 0x800000) << (exponent - 1)
    return -significand if bits & SIGN else significand


def _pack(n, scale, fraction=23, bias=127, divisor=1):
    """Round positive n * 2**scale / divisor to nearest, breaking ties to even."""
    if not n:
        return 0
    order = n.bit_length() - divisor.bit_length()
    if divisor != 1 and (n << max(0, -order)) < (divisor << max(0, order)):
        order -= 1
    # Gradual underflow clamps the spacing, not the significand.
    power = max(order + scale, 1 - bias)
    shift = power - fraction - scale
    denominator = divisor << max(0, shift)
    q, r = divmod(n << max(0, -shift), denominator)
    if 2 * r > denominator or (2 * r == denominator and q & 1):
        q += 1
    # The implicit leading bit, including a carry out, increments the exponent.
    encoded = ((power + bias - 1) << fraction) + q
    return min(encoded, (2 * bias + 1) << fraction)


def add(a, b):
    x, y = a & MAG, b & MAG
    if x >= INF or y >= INF:
        if x > INF or y > INF or (x == y and a != b):
            return NAN
        return a if x == INF else b
    total = _units(a) + _units(b)
    if not total:
        return a & b & SIGN
    return (SIGN if total < 0 else 0) | _pack(abs(total), -149)


def mul(a, b):
    x, y = a & MAG, b & MAG
    sign = (a ^ b) & SIGN
    if x >= INF or y >= INF:
        if x > INF or y > INF or not x or not y:
            return NAN
        return sign | INF
    return sign | _pack(abs(_units(a) * _units(b)), -298)


def fma(a, b, c):
    if (a & MAG) >= INF or (b & MAG) >= INF:
        return add(mul(a, b), c)
    if (c & MAG) >= INF:
        return c if (c & MAG) == INF else NAN
    total = _units(a) * _units(b) + (_units(c) << 149)
    if not total:
        return (a ^ b) & c & SIGN
    return (SIGN if total < 0 else 0) | _pack(abs(total), -298)


def div(a, b):
    x, y = a & MAG, b & MAG
    sign = (a ^ b) & SIGN
    if x > INF or y > INF or (x == y and x in (0, INF)):
        return NAN
    if not y or x == INF:
        return sign | INF
    if not x or y == INF:
        return sign
    return sign | _pack(abs(_units(a)), 0, divisor=abs(_units(b)))


def sqrt(a):
    if not (a & MAG) or a == INF:
        return a
    if a & SIGN or a > INF:
        return NAN
    # Even the smallest positive f32 has a normal square root. Keep all
    # integral 2**-149 units and one sticky bit for inexact square roots.
    radicand = _units(a) << 149
    root = isqrt(radicand)
    return _pack(2 * root + (root * root != radicand), -150)


def integral(a, mode):
    """FP32 floor, ceil, trunc or nearest-even round, including negative zero."""
    if (a & MAG) >= INF:
        return NAN if (a & MAG) > INF else a
    step = 1 << 149
    q, r = divmod(abs(_units(a)), step)
    if mode == "round":
        q += 2 * r > step or (2 * r == step and q & 1)
    elif (mode == "floor" and a & SIGN) or (mode == "ceil" and not (a & SIGN)):
        q += bool(r)
    return (a & SIGN) | _pack(q, 0)


def fmod(a, b):
    if (a & MAG) >= INF or (b & MAG) > INF or not (b & MAG):
        return NAN
    if (b & MAG) == INF:
        return a
    return (a & SIGN) | _pack(abs(_units(a)) % abs(_units(b)), -149)


def order(bits):
    """Monotonic key for non-NaNs, treating the two zeros as equal."""
    return -(bits & MAG) if bits & SIGN else bits


def maximum(a, b, maxnum=False):
    if (a & MAG) > INF:
        return b if maxnum and (b & MAG) <= INF else NAN
    if (b & MAG) > INF:
        return a if maxnum else NAN
    if maxnum and not ((a | b) & MAG):
        return a & b
    return b if order(b) > order(a) else a


def narrow(bits, dtype):
    """Round f32 to the actual 16-bit storage representation."""
    fraction, bias = {"f16": (10, 15), "bf16": (7, 127)}[dtype]
    if (bits & MAG) > INF:
        return ((2 * bias + 1) << fraction) | (1 << (fraction - 1))
    sign = (bits & SIGN) >> 16
    if (bits & MAG) == INF:
        return sign | ((2 * bias + 1) << fraction)
    return sign | _pack(abs(_units(bits)), -149, fraction, bias)


def widen(bits, dtype):
    """Exact expansion into an f32 VMEM lane."""
    if dtype == "bf16":
        return bits << 16
    if dtype != "f16":
        raise ValueError(f"Unknown narrow floating type {dtype}")
    sign = (bits & 0x8000) << 16
    exponent = (bits >> 10) & 31
    mantissa = bits & 1023
    if exponent == 31:
        return sign | INF | (mantissa << 13)
    if exponent == 0:
        return sign | _pack(mantissa, -24)
    return sign | ((exponent + 112) << 23) | (mantissa << 13)
