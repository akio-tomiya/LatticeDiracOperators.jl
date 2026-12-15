#pragma once
#include <complex>
#include <vector>

// The standard Bridge++ Solver classes call exit() on iteration exhaustion.
// Keep bounded iteration here, using Bridge++ operators, fields and reductions.
// All OpenMP threads enter solve together and share only the lattice fields.
class CpuKrylov {
    AFopr<Field>& op;
    const int method, m, limit;
    const double tol;
    std::vector<Field> v;

    void cg(Field& x, const Field& b, double target, int& count) {
        Field &r = v[0], &p = v[1], &q = v[2], &z = v[3];
        const bool nr = method == BRIDGE_CGNR;
        copy(r, b);
        if (nr) op.mult_dag(p, r);
        else copy(p, r);
        double rr = p.norm2();
        for (int k = 0; k < limit; ++k) {
            if (nr) op.mult(q, p);
            else op.mult_dag(q, p);
            ++count;
            const double qq = q.norm2();
            if (!(qq > 0 && rr > 0)) return;
            const double alpha = rr / qq;
            axpy(x, alpha, nr ? p : q);
            if (!nr) op.mult(z, q);
            axpy(r, -alpha, nr ? q : z);
            const double r2 = r.norm2();
            if (r2 <= target) return;
            if (nr) op.mult_dag(z, r);
            const double next = nr ? z.norm2() : r2;
            aypx(next / rr, p, nr ? z : r);
            rr = next;
        }
    }

    void gmres(Field& x, const Field& b, double target, int& count) {
        std::vector<std::vector<dcomplex>> h(m + 1, std::vector<dcomplex>(m));
        std::vector<dcomplex> s(m), g(m + 1);
        std::vector<double> c(m);
        copy(v[0], b);
        for (int cycle = 0; cycle < limit; ++cycle) {
            const double rr = v[0].norm2();
            if (!(rr > target)) return;
            scal(v[0], 1 / std::sqrt(rr));
            g[0] = std::sqrt(rr);
            int size = 0;
            for (int j = 0; j < m; ++j) {
                Field& w = v[j + 1];
                op.mult(w, v[j]);
                ++count;
                for (int i = 0; i <= j; ++i) {
                    h[i][j] = dotc(v[i], w);
                    axpy(w, -h[i][j], v[i]);
                }
                const double norm = std::sqrt(w.norm2());
                // Apply the previous complex Givens rotations, then zero h[j+1,j].
                for (int i = 0; i < j; ++i) {
                    const dcomplex a = h[i][j], d = h[i + 1][j];
                    h[i][j] = c[i] * a + s[i] * d;
                    h[i + 1][j] = -std::conj(s[i]) * a + c[i] * d;
                }
                const double a = std::abs(h[j][j]), length = std::hypot(a, norm);
                if (!(length > 0)) break;
                c[j] = a / length;
                s[j] = (a ? h[j][j] / a : dcomplex(1)) * (norm / length);
                h[j][j] = c[j] * h[j][j] + s[j] * norm;
                g[j + 1] = -std::conj(s[j]) * g[j];
                g[j] *= c[j];
                ++size;
                if (norm == 0 || std::norm(g[j + 1]) <= target) break;
                scal(w, 1 / norm);
            }
            if (!size) return;
            for (int i = size - 1; i >= 0; --i) {
                for (int j = i + 1; j < size; ++j) g[i] -= h[i][j] * g[j];
                g[i] /= h[i][i];
                axpy(x, g[i], v[i]);
            }
            op.mult(v[0], x);
            aypx(-1.0, v[0], b);
        }
    }

    void bicgstab(Field& x, const Field& b, double target, int& count) {
        Field *r = v.data(), *u = r + m + 1, *w = u + m + 1;
        std::vector<double> sigma(m + 1);
        copy(r[0], b);
        u[0].set(0.0);
        dcomplex alpha = 0, previous = 1;
        int cap = m;
        double rr = b.norm2();
        for (int cycle = 0; cycle < limit; ++cycle) {
            int degree = 0;
            dcomplex rayleigh = 0;
            for (int j = 0; j < cap; ++j) {
                const dcomplex rho = dotc(b, r[j]);
                if (std::abs(previous) == 0 || std::abs(rho) == 0) return;
                const dcomplex beta = alpha * (rho / previous);
                previous = rho;
                for (int i = 0; i <= j; ++i) aypx(-beta, u[i], r[i]);
                op.mult(u[j + 1], u[j]);
                ++count;
                const dcomplex denom = dotc(b, u[j + 1]);
                if (std::abs(denom) == 0) return;
                alpha = rho / denom;
                for (int i = 0; i <= j; ++i) axpy(r[i], -alpha, u[i + 1]);
                axpy(x, alpha, u[0]);
                if (r[0].norm2() <= target) return;
                op.mult(r[j + 1], r[j]);
                ++count;
                ++degree;
                if (method == BRIDGE_BICGSTAB_DS_L || method == BRIDGE_BICGSTAB_IDS_L) {
                    const double norm = r[j].norm2();
                    if (!(norm > 0)) return;
                    const dcomplex next = dotc(r[j], r[j + 1]) / norm;
                    if (std::abs(next - rayleigh) < 0.1 * std::abs(next)) break;
                    rayleigh = next;
                }
            }
            // Apply the same orthogonalization to the correction and search
            // bases so that D*w[j] = r[j] throughout residual minimization.
            for (int j = 1; j <= degree; ++j) copy(w[j], r[j - 1]);
            for (int j = 1; j <= degree; ++j) {
                for (int i = 1; i < j; ++i) {
                    const dcomplex t = dotc(r[i], r[j]) / sigma[i];
                    axpy(r[j], -t, r[i]);
                    axpy(w[j], -t, w[i]);
                    axpy(u[j], -t, u[i]);
                }
                sigma[j] = r[j].norm2();
                if (!(sigma[j] > 0)) return;
                const dcomplex omega = dotc(r[j], r[0]) / sigma[j];
                axpy(x, omega, w[j]);
                axpy(r[0], -omega, r[j]);
                axpy(u[0], -omega, u[j]);
                if (j == degree) previous *= -omega;
            }
            const double next = r[0].norm2();
            if (!(next > target)) return;
            if (method == BRIDGE_BICGSTAB_IDS_L)
                cap = std::abs(next / rr - 1) < 0.1 ? m : degree;
            rr = next;
        }
    }

public:
    CpuKrylov(AFopr<Field>* system, int kind, int dim, int cycles, double tolerance)
        : op(*system), method(kind), m(std::max(1, dim)), limit(cycles), tol(tolerance),
          v(method == BRIDGE_GMRES ? m + 1 :
            (method == BRIDGE_CGNR || method == BRIDGE_CGNE) ? 4 : 3 * (m + 1)) {
        for (auto& f : v) f.reset(op.field_nin(), op.field_nvol(), op.field_nex());
    }

    void solve(Field& x, const Field& b, int& count, double&) {
        x.set(0.0);
        count = 0;
        const double target = tol * tol * b.norm2();
        if (method == BRIDGE_CGNR || method == BRIDGE_CGNE) cg(x, b, target, count);
        else if (method == BRIDGE_GMRES) gmres(x, b, target, count);
        else bicgstab(x, b, target, count);
    }
};
