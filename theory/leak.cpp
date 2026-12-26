#include <quadmath.h>
#include <cstdio>
#include <vector>
#include <algorithm>
typedef __float128 Q;
static int mirror(int w, int n) { int r = 0; for (int i = 0; i < n; i++) r |= ((w >> i) & 1) << (n - 1 - i); return r; }
static Q kl(const std::vector<Q>& P, int n) {
    Q s = 0;
    for (int w = 0; w < (int)P.size(); w++) {
        Q F = P[mirror(w, n)], r = (P[w] - F) / F;
        s += fabsq(r) < 0.1Q ? F * ((1 + r) * log1pq(r) - r) : P[w] * logq(P[w] / F) - P[w] + F;
    }
    return s;
}
static Q sigma(int m, Q h, Q J, const double* a) {
    int n = 1 << m;
    std::vector<Q> T(n * n, 0), p(2 * n), q(n), B(2 * n);
    for (int c = 0; c < n; c++) {
        Q g = h;
        for (int k = 0; k < m; k++) g += J * (Q)a[k] * ((c >> k) & 1 ? -1 : 1);
        for (int y = 0; y < 2; y++) {
            p[2 * c + y] = 1 / (1 + expq(y ? 2 * g : -2 * g));
            T[c * n + ((2 * c + y) & (n - 1))] += p[2 * c + y];
        }
    }

    for (int k = n - 1; k > 0; k--) {
        Q s = 0;
        for (int j = 0; j < k; j++) s += T[k * n + j];
        for (int i = 0; i < k; i++) {
            Q t = T[i * n + k];
            if (t == 0) continue;
            t = T[i * n + k] = t / s;
            for (int j = 0; j < k; j++) if (T[k * n + j] != 0) T[i * n + j] += t * T[k * n + j];
        }
    }
    Q z = q[0] = 1;
    for (int k = 1; k < n; k++) { q[k] = 0; for (int i = 0; i < k; i++) q[k] += q[i] * T[i * n + k]; z += q[k]; }
    for (int c = 0; c < n; c++) { q[c] /= z; for (int y = 0; y < 2; y++) B[2 * c + y] = q[c] * p[2 * c + y]; }
    return kl(B, m + 1) - kl(q, m);
}
int main() {
    int m; double h, J, a[8]; char out[64];
    while (scanf("%d %lf %lf", &m, &h, &J) == 3) {
        for (int k = 0; k < m; k++) if (scanf("%lf", a + k) != 1) return 1;
        quadmath_snprintf(out, sizeof out, "%.25Qe", sigma(m, h, J, a)); puts(out);
    }
}