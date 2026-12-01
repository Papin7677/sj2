#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <omp.h>

#define MAX_ROW 6000
#define MAX_ITER 1000


int mandel_in(float cre,float cim)
{
    int i;
    float newr,zre=cre;
    float newi,zim=cim;
    for(i = 0; i < MAX_ITER; i++)
    {
        newr=zre*zre-zim*zim+cre;
        newi=2.0*zre*zim+cim;
        if ((newr*newr+newi*newi)>=4.0) break;
        zre=newr;
        zim=newi;
    }
    return i;
}

// zacatek casti k modifikaci
// beginning of part for modification

// Tunables (can be overridden at compile time, e.g. -DVW=32 -DSTEPS=16)
#ifndef VW
#define VW 32        // pixels processed together by one thread (SIMD lanes)
#endif
#ifndef STEPS
#define STEPS 8      // iterations done between two checks for finished pixels
#endif
#ifndef CHUNK
#define CHUNK 256    // pixels a thread takes from the shared counter at once
#endif

// Points of the main cardioid and the period-2 bulb never escape -> MAX_ITER.
// Checked in double with a small margin, so points close to the border
// (where float rounding could matter) are still iterated normally.
static inline int surely_inside(const float cre, const float cim)
{
    const double x  = cre, y2 = (double)cim*cim;
    const double xq = x - 0.25;
    const double q  = xq*xq + y2;
    if (q*(q + xq) < 0.25*y2 - 1e-6*q) return 1;      // main cardioid
    const double x1 = x + 1.0;
    return x1*x1 + y2 < 0.0625 - 1e-6;                 // period-2 bulb
}

void mandel(float sx,float sy,float rx,float ry,int resol,int * __restrict out)
{
    const float stepx = rx/resol;
    const float stepy = ry/resol;
    const int total = resol*resol;
    int next = 0;                                // shared work counter

    #pragma omp parallel
    {
        // state of the VW pixels this thread is working on (one per lane)
        alignas(64) float cr[VW], ci[VW];        // c
        alignas(64) float zr[VW], zi[VW];        // z
        alignas(64) float zr2[VW], zi2[VW];      // zr*zr, zi*zi (reused)
        alignas(64) int   cnt[VW], fin[VW], live[VW], idx[VW];
        int pos = 0, end = 0, active = 0;

        // index of the next pixel that must be iterated, -1 = no more work
        auto fetch = [&]() -> int {
            for (;;)
            {
                if (pos == end)
                {
                    int start;
                    #pragma omp atomic capture
                    { start = next; next += CHUNK; }
                    if (start >= total) return -1;
                    pos = start;
                    end = (start + CHUNK < total) ? start + CHUNK : total;
                }
                const int p  = pos++;
                const int yi = p / resol, xi = p - yi*resol;
                if (!surely_inside(sx + xi*stepx, sy + yi*stepy)) return p;
                out[p] = MAX_ITER;
            }
        };

        // put pixel p into lane k (p < 0: lane becomes idle)
        auto load = [&](const int k, const int p) {
            float a = 0.0f, b = 0.0f;
            live[k] = (p >= 0);
            if (p >= 0)
            {
                const int yi = p / resol, xi = p - yi*resol;
                a = sx + xi*stepx;               // same expressions as testik
                b = sy + yi*stepy;
                idx[k] = p;
                active++;
            }
            cr[k] = zr[k] = a;  zr2[k] = a*a;
            ci[k] = zi[k] = b;  zi2[k] = b*b;
            cnt[k] = 0;
        };

        for (int k = 0; k < VW; k++) load(k, fetch());

        while (active > 0)
        {
            int anyfin = 0;

            // loop interchange: lanes are the inner (vectorized) loop, the
            // iterations of mandel_in run STEPS at a time for all lanes
            #pragma omp simd reduction(|:anyfin) aligned(cr,ci,zr,zi,zr2,zi2,cnt,fin,live:64)
            for (int k = 0; k < VW; k++)
            {
                const float c_r = cr[k], c_i = ci[k];
                float a = zr[k], b = zi[k], a2 = zr2[k], b2 = zi2[k];
                int n = cnt[k], f = 0;

                #pragma GCC unroll 32
                for (int s = 0; s < STEPS; s++)
                {
                    // identical to mandel_in:
                    //   newr = zre*zre - zim*zim + cre    (squares reused)
                    //   newi = 2.0*zre*zim + cim          (product of two floats is
                    //     exact in double, FMA rounds the exact sum once -> same value)
                    const float nr = a2 - b2 + c_r;
                    const float ni = fmaf(a + a, b, c_i);
                    a = nr;  b = ni;
                    a2 = nr*nr;  b2 = ni*ni;
                    f |= !(a2 + b2 < 4.0f);              // escaped (stays set)
#if MAX_ITER % STEPS == 0
                    n += !f;           // a batch can never cross MAX_ITER
#else
                    n += !f & (n < MAX_ITER);
#endif
                }
                zr[k] = a;  zi[k] = b;  zr2[k] = a2;  zi2[k] = b2;
                cnt[k] = n;
                fin[k] = (f | (n >= MAX_ITER)) & live[k];
                anyfin |= fin[k];
            }

            // store finished pixels and refill their lanes with new ones
            if (anyfin)
                for (int k = 0; k < VW; k++)
                    if (fin[k])
                    {
                        out[idx[k]] = cnt[k];
                        active--;
                        load(k, fetch());
                    }
        }
    }
}

// konec casti k modifikaci
// end of part for modification


int testik(float sx,float sy,float rx,float ry,int resol,int *out)
{
    int i;
    int err=0;
    float stepx=rx/resol;
    float stepy=ry/resol;


    for(i = 0; i < 10000; i++)
    {
        int xi = rand()%resol;
        int yi = rand()%resol;

        float cre=sx+xi*stepx;
        float cim=sy+yi*stepy;


        int refi=mandel_in(cre,cim);
        if (abs(out[yi*resol+xi]-refi)>10)
        {
            printf("%d %d out=%d r=%d\n",xi,yi,out[yi*resol+xi],refi);
            err++;
        }

    }
    return err;
}


void tisk(int *x,int ni)
{
    int i,j,s=0;
    for(i=0; i<ni; i++)
    {
        for(j=0; j<ni; j++)
        {
            s=x[i*ni+j];
            if (s<4)
            {
                printf(" ");
                continue;
            }
            if (s<16)
            {
                printf(".");
                continue;
            }
            if (s<64)
            {
                printf("-");
                continue;
            }
            if (s<256)
            {
                printf("+");
                continue;
            }
            printf("*");
        }
        printf("\n");
    }
}


int main( void )
{


    int N,i,ni;
    int *mA;
    double stime,etime,s_delta=0.0;

    srand (time(NULL));

    float sx,sy,rx,ry;

    for(N=0; N<8; N++)
    {
        switch(N)
        {
        case 0:
        case 4:
            ni=1024;
            break;
        case 1:
        case 5:
            ni=3044;
            break;
        case 2:
        case 6:
            ni=4800;
            break;
        case 3:
        case 7:
            ni=6000;
            break;
        }
        switch(N)
        {
        case 0:
        case 1:
        case 2:
        case 3:
            sx=-2.1;
            sy=-1.0;
            rx=3.0;
            ry=2.0;
            break;
        case 4:
        case 5:
        case 6:
        case 7:
            sx=-0.420420;
            sy=0.575900;
            rx=0.009100;
            ry=0.027320;
            break;
        }

        printf("%i ",N);
        mA=(int *)malloc(ni * ni* sizeof(int));
        stime=omp_get_wtime();

        // improve performance of this call
        // vylepsit vykonnost tohoto volani


        mandel(sx,sy,rx,ry,ni,mA);
        etime=omp_get_wtime();
        i=testik(sx,sy,rx,ry,ni,mA);
        s_delta+=(etime-stime);
        printf("%i %g ",i,(etime-stime));
        printf("\n");
        if (i>0)
        {
            printf("Incorrect result !!!\n SJ2 points: 0\n");
            return 0;
        }
        if ((N==0)&&(s_delta>0.7))
        {
            printf("Time limit for N=0 (0.7 second) is reached (time=%g s). SJ2 points: 0\n",s_delta);
            return 0;
        }

        if (s_delta>5.0)
        {
            printf("Total time limit (5 sec) is reached (time=%g s). SJ2 points: 0\n",s_delta);
            return 0;
        }

        free(mA);
    }
    double b=0.74/s_delta*12.0;
    if (b>15.0) b=15.0;
    printf("Total time: %g\n",s_delta);
    printf("SJ2 points: %g\n",b);
    return 0;
}



