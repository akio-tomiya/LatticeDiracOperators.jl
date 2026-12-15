// Native Bridge++ 2.1.3 Wilson HMC. No external configuration or random inputs.
#include <mpi.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include "Field/field_F.h"
#include "bridge_setup.h"
#undef Nc
#include "Fopr/fopr_Wilson.h"
#include "Solver/solver.h"
#include "Force/Fermion/force_F_Wilson_Nf2.h"
#include "Action/Gauge/action_G_Plaq.h"
#include "Action/Fermion/action_F_Standard_lex.h"
#include "Measurements/Fermion/fprop_Standard_lex.h"
#include "HMC/hmc_General.h"
#include "HMC/builder_Integrator.h"
#include "Tools/randomNumbers_MT19937.h"

static void run(int L, int outer, int inner, double tau, int reps,
                const std::string& method, int rank, int ranks) {
    Field_G U(L*L*L*L/ranks,4);
    RandomNumbers_MT19937 rng(2026UL);
    U.set_random(&rng);
    Parameters p;
    p.set_double("hopping_parameter",0.08);
    p.set_double("beta",5.5);
    p.set_int_vector("boundary_condition",{1,1,1,-1});
    p.set_string("gamma_matrix_type","Chiral");
    p.set_string("verbose_level","Crucial");
    Action_G_Plaq gauge(p);
    Fopr_Wilson op(p);
    Force_F_Wilson_Nf2 force(p);
    std::unique_ptr<Solver> md(Solver::New(method,&op)), energy(Solver::New(method,&op));
    if (!md || !energy) MPI_Abort(MPI_COMM_WORLD,2);
    md->set_parameters(1000,1,1.e-24);
    energy->set_parameters(1000,1,1.e-24);
    Fprop_Standard_lex prop_md(md.get()), prop_h(energy.get());
    Action_F_Standard_lex fermion(&op,&force,&prop_md,&prop_h);
    Parameters report;
    report.set_string("verbose_level","General");
    fermion.set_parameters(report);
    ActionList actions(2);
    actions.append(0,&fermion);
    actions.append(1,&gauge);
    Builder_Integrator builder(actions);
    builder.set_parameters("Leapfrog",{outer,inner},10,0.0);
    Integrator* integrator=builder.build();
    report.set_double("trajectory_length",tau);
    report.set_bool("Metropolis_test",true);
    HMC_General hmc(actions,integrator,&rng,report);
    for (int i=1;i<=reps;++i) {
        MPI_Barrier(MPI_COMM_WORLD);
        double start=MPI_Wtime();
        double plaq=hmc.update(U);
        double dt=MPI_Wtime()-start, slow;
        MPI_Allreduce(&dt,&slow,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
        if (!std::isfinite(plaq)) MPI_Abort(MPI_COMM_WORLD,3);
        if (rank==0) {
            std::printf("native,%d,%d,%d,%d,%.17g,%s,%d,%.12g,%.16g\n",
                        L,ranks,outer,inner,tau,method.c_str(),i,slow,plaq);
            std::fflush(stdout);
        }
    }
}

int main(int argc,char** argv) {
    if (argc!=7) {
        std::fprintf(stderr,"usage: native_hmc L outer inner tau trajectories CG|BiCGStab_Cmplx\n");
        return 1;
    }
    int provided,rank,n;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_SERIALIZED,&provided);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&n);
    int L=std::atoi(argv[1]), outer=std::atoi(argv[2]), inner=std::atoi(argv[3]);
    double tau=std::atof(argv[4]);
    int reps=std::atoi(argv[5]);
    std::string method(argv[6]);
    if (L<=0 || L%n || outer<=0 || inner<=0 || !(tau>0.) || reps<=0 ||
        (method!="CG" && method!="BiCGStab_Cmplx")) MPI_Abort(MPI_COMM_WORLD,1);
    bridge_initialize(&argc,&argv);
    bridge_setup({L,L,L,L},{1,1,1,n},1,3,"stdout","Crucial");
    run(L,outer,inner,tau,reps,method,rank,n);
    bridge_finalize();
}
