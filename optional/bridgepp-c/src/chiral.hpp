// Private adapters for Bridge++ 2.1.3. Keep the optional factory members
// uninstantiated for AField and pass the Wilson kernel explicitly.
#include "Fopr/afopr_Overlap.h"
#include "Force/Fermion/force_F_Domainwall.h"
#ifdef BRIDGE_PACKED_FIELDS
#include "Fopr/afopr_Sign-tmpl.h"
#include "Fopr/afopr_Overlap-tmpl.h"
#include "Fopr/afopr_Domainwall_5din.h"
#include "Fopr/afopr_Domainwall_5din_eo.h"
// ASolver_CGNR requests DDdag when solving the adjoint. The 2.1.3
// QXS 5din implementation only exposes the opposite normal product.
// Both packed backends only count DdagD, which has the same flop count.
struct Domainwall : AFopr_Domainwall_5din<NativeField> {
    using Base = AFopr_Domainwall_5din<NativeField>;
    using Base::mult;
    using Base::flop_count;
#ifdef USE_ALT_QXS
    NativeField tmp;
    explicit Domainwall(const Parameters& p) : Base(p) {
        tmp.reset(field_nin(), field_nvol(), field_nex());
    }
    void mult(NativeField& out, const NativeField& in, std::string mode) override {
        if (mode != "DDdag") return Base::mult(out,in,mode);
        Base::mult(tmp,in,"Ddag");
#pragma omp barrier
        Base::mult(out,tmp,"D");
    }
#else
    using Base::Base;
#endif
    double flop_count(std::string mode) override {
        return Base::flop_count(mode == "DDdag" ? "DdagD" : mode);
    }
};
using DomainwallEO = AFopr_Domainwall_5din_eo<NativeField>;
#else
#include "Fopr/fopr_Domainwall_eo.h"
using Domainwall = Fopr_Domainwall;
using DomainwallEO = Fopr_Domainwall_eo;
#endif

// The argument-free flop counters for Overlap and Sign in 2.1.3
// omit a return. Report unavailable instead of calling either counter.
struct Overlap : AFopr_Overlap<NativeField> {
    using AFopr_Overlap<NativeField>::AFopr_Overlap;
    double flop_count() override { return 0; }
    double flop_count(const std::string) override { return 0; }
};

static bool domainwall(int kind) {
    return kind == BRIDGE_DOMAINWALL || kind == BRIDGE_MOBIUS || kind == BRIDGE_GENERALIZED_WALL;
}

#ifdef BRIDGE_PACKED_FIELDS
// Chiral external basis to the Dirac basis of the 5din kernels.
// QXS stores spin before color and absorbs gamma4 into the conversion.
static void transfer_wall(NativeIndex& idx, NativeField& field, Field& host, bool upload) {
#ifdef USE_ALT_ACCEL
    if (!upload) field.update_host();
#endif
    const double scale = 1 / std::sqrt(2.0);
#pragma omp parallel for
    for (int site = 0; site < host.nvol(); ++site)
        for (int l = 0; l < host.nex(); ++l)
            for (int c = 0; c < 3; ++c)
                for (int s = 0; s < 2; ++s)
                    for (int ri = 0; ri < 2; ++ri) {
                        const int k = ri + 2*(c+3*s) + 24*(site + host.nvol()*l);
                        double *p = host.ptr(0) + k;
#ifdef USE_ALT_QXS
                        const int i = idx.idx(ri + 2*(s+4*c) + 24*l, field.nin(), site, 0);
                        const int j = idx.idx(ri + 2*(s+2+4*c) + 24*l, field.nin(), site, 0);
                        if (upload) {
                            field.set(i, (p[0]-p[12])*scale);
                            field.set(j, -(p[0]+p[12])*scale);
                        } else {
                            p[0] = (field.cmp(i)-field.cmp(j))*scale;
                            p[12] = -(field.cmp(i)+field.cmp(j))*scale;
                        }
#else
                        const int i = idx.idx(ri + 2*(c+3*s) + 24*l, field.nin(), site, 0);
                        const int j = idx.idx(ri + 2*(c+3*(s+2)) + 24*l, field.nin(), site, 0);
                        if (upload) {
                            field.set_host(i, (p[0]-p[12])*scale);
                            field.set_host(j, (p[0]+p[12])*scale);
                        } else {
                            p[0] = (field.cmp_host(i)+field.cmp_host(j))*scale;
                            p[12] = (field.cmp_host(j)-field.cmp_host(i))*scale;
                        }
#endif
                    }
#ifdef USE_ALT_ACCEL
    if (upload) field.update_device();
#endif
}
#endif
