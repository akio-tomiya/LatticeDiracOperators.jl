// Benchmark-only entry points in a separate build of the combined wrapper.
// Keep both checkerboards in Bridge++ storage throughout the timing loop.
#include "bridge_fermion.cpp"

struct Hops {
    WilsonEO op;
    NativeField xe, xo, ye, yo;
#ifdef USE_ALT_ACCEL
    AIndex_eo<double, NativeField::IMPL> index;
#else
    Index_eo index;
#endif
    Hops(BridgeSolver& s, BridgeFermion& x) : op(s.force_params) {
        op.set_mode("D");
        op.set_config(&s.gauge);
        for (auto f : {&xe,&xo,&ye,&yo}) f->reset(24,CommonParameters::Nvol()/2,1);
#ifdef USE_ALT_ACCEL
        index.split(xe,xo,x.native());
#else
        index.convertField(xe,x.native(),0);
        index.convertField(xo,x.native(),1);
#endif
    }
};

extern "C" Hops* bench_hops_create(BridgeSolver *s, BridgeFermion *x) {
    return new Hops(*s,*x);
}
extern "C" void bench_hops_apply(Hops *p, int mode) {
    // One host thread. Each call to mult writes exactly one parity.
    if (mode != 1) p->op.mult(p->ye,p->xo,"Deo");
    if (mode != 0) p->op.mult(p->yo,p->xe,"Doe");
    if (mode == 3) {
        axpy(p->ye,1.0,p->xe);
        axpy(p->yo,1.0,p->xo);
    }
}
extern "C" void bench_hops_merge(Hops *p, BridgeFermion *y) {
#ifdef USE_ALT_ACCEL
    p->index.merge(y->native(),p->ye,p->yo);
#else
    p->index.reverseField(y->native(),p->ye,0);
    p->index.reverseField(y->native(),p->yo,1);
#endif
}
extern "C" void bench_hops_destroy(Hops *p) { delete p; }
