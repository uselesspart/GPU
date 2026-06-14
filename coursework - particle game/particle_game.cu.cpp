// Курсовая: particle game

#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdlib>
#include <chrono>

#define gpuErrchk(call)                                                        \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::cerr << "CUDA error " << cudaGetErrorString(_err)             \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;   \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

// Отрезок-«плоскость» с предрассчитанной нормалью n (внутрь канала) и направлением u
struct Seg { float ax, ay, bx, by, nx, ny, ux, uy, len; };

// Сцена: предметы + параметры мира
struct Scene {
    float W, H, gravity, partR, eObj;   // мир, гравитация, радиус частицы, упругость о предметы
    Seg  fL, fR;                        // две плоскости-воронка
    float cx, cy, cR;                   // сфера (круг)
    float bx, by, bhx, bhy;             // куб (квадрат): центр и полуразмеры
    float basX0, basX1, basTopY;        // корзина внизу по центру
};

// Эмиттеры двух потоков частиц
struct Emit {
    float topY, speed, posSpread, velSpread, e0x, e1x, respawnDelay;
};

__host__ __device__ inline unsigned wang(unsigned s) {
    s = (s ^ 61u) ^ (s >> 16); s *= 9u; s ^= s >> 4; s *= 0x27d4eb2du; s ^= s >> 15; return s;
}
__host__ __device__ inline float u01(unsigned s) { return (wang(s) & 0xffffffu) / 16777216.0f; }

// Отражение от отрезка с упругостью e (только с лицевой стороны нормали, в пределах отрезка)
__host__ __device__ inline void reflectSeg(float& px, float& py, float& vx, float& vy,
                                           Seg s, float r, float e) {
    float t = ((px - s.ax) * s.ux + (py - s.ay) * s.uy) / s.len;
    if (t < 0.0f || t > 1.0f) return;
    float sd = (px - s.ax) * s.nx + (py - s.ay) * s.ny;
    if (sd < r && sd > -2.0f) {
        float pen = r - sd;
        px += s.nx * pen; py += s.ny * pen;
        float vn = vx * s.nx + vy * s.ny;
        if (vn < 0.0f) { vx -= (1.0f + e) * vn * s.nx; vy -= (1.0f + e) * vn * s.ny; }
    }
}

__host__ __device__ inline void reflectCircle(float& px, float& py, float& vx, float& vy,
                                              float cx, float cy, float R, float r, float e) {
    float dx = px - cx, dy = py - cy;
    float rr = R + r, d2 = dx * dx + dy * dy;
    if (d2 < rr * rr) {
        float d = sqrtf(d2);
        if (d < 1e-4f) { d = 1e-4f; dx = 0.0f; dy = 1.0f; }
        float nx = dx / d, ny = dy / d;
        px = cx + nx * rr; py = cy + ny * rr;
        float vn = vx * nx + vy * ny;
        if (vn < 0.0f) { vx -= (1.0f + e) * vn * nx; vy -= (1.0f + e) * vn * ny; }
    }
}

__host__ __device__ inline void reflectBox(float& px, float& py, float& vx, float& vy,
                                           float cx, float cy, float hx, float hy, float r, float e) {
    float lx = px - cx, ly = py - cy;
    float ex = hx + r, ey = hy + r;
    if (fabsf(lx) < ex && fabsf(ly) < ey) {
        float ox = ex - fabsf(lx), oy = ey - fabsf(ly);   // глубины проникновения по осям
        if (ox < oy) {                                    
            float s = (lx > 0.0f) ? 1.0f : -1.0f;
            px = cx + s * ex;
            if (vx * s < 0.0f) vx = -e * vx;
        } else {                                          // по Y
            float s = (ly > 0.0f) ? 1.0f : -1.0f;
            py = cy + s * ey;
            if (vy * s < 0.0f) vy = -e * vy;
        }
    }
}

// Шаг одной частицы. Возвращает тип частицы, если она в этот шаг попала в корзину, иначе -1.
__host__ __device__ inline int simParticle(int i,
    const float* ipx, const float* ipy, const float* ivx, const float* ivy,
    const int* iact, const int* itype, const float* itmr, const int* ircnt,
    float& opx, float& opy, float& ovx, float& ovy, int& oact, float& otmr, int& orcnt,
    int N, float dt, Scene S, Emit E)
{
    int ti = itype[i];
    int act = iact[i];
    float px = ipx[i], py = ipy[i], vx = ivx[i], vy = ivy[i], tmr = itmr[i];
    int rc = ircnt[i];

    if (!act) {                       // неактивна: ждём респавн, потом эмитируем из потока
        tmr -= dt;
        if (tmr <= 0.0f) {
            unsigned seed = (unsigned)i * 9781u + (unsigned)rc * 6271u + 1u;
            float rx = u01(seed) * 2.0f - 1.0f;
            float rv = u01(seed ^ 0x9e3779b9u) * 2.0f - 1.0f;
            float ex = (ti == 0) ? E.e0x : E.e1x;
            px = ex + rx * E.posSpread; py = E.topY;
            vx = rv * E.velSpread;      vy = -E.speed;
            act = 1; tmr = 0.0f; rc++;
        }
        opx = px; opy = py; ovx = vx; ovy = vy; oact = act; otmr = tmr; orcnt = rc;
        return -1;
    }

    // абсолютно упругое столкновение с частицами ДРУГОГО типа (равные массы -> обмен
    // нормальной компоненты). Читаем старый буфер -> детерминированно и без гонок.
    float dvx = 0.0f, dvy = 0.0f, spx = 0.0f, spy = 0.0f;
    float minD = 2.0f * S.partR;
    for (int j = 0; j < N; ++j) {
        if (j == i || !iact[j] || itype[j] == ti) continue;
        float dx = px - ipx[j], dy = py - ipy[j];
        float d2 = dx * dx + dy * dy;
        if (d2 < minD * minD && d2 > 1e-6f) {
            float d = sqrtf(d2);
            float nx = dx / d, ny = dy / d;
            float rel = (vx - ivx[j]) * nx + (vy - ivy[j]) * ny;
            if (rel < 0.0f) { dvx -= rel * nx; dvy -= rel * ny; }
            float ov = minD - d;
            spx += nx * ov * 0.5f; spy += ny * ov * 0.5f;          
        }
    }
    vx += dvx; vy += dvy;
    px += spx; py += spy;

    vy -= S.gravity * dt;
    px += vx * dt; py += vy * dt;

    // отражение/стекание от предметов
    reflectSeg(px, py, vx, vy, S.fL, S.partR, S.eObj);
    reflectSeg(px, py, vx, vy, S.fR, S.partR, S.eObj);
    reflectCircle(px, py, vx, vy, S.cx, S.cy, S.cR, S.partR, S.eObj);
    reflectBox(px, py, vx, vy, S.bx, S.by, S.bhx, S.bhy, S.partR, S.eObj);

    int btype = -1;
    if (px >= S.basX0 && px <= S.basX1 && py <= S.basTopY) {        // попала в корзину
        btype = ti; act = 0; tmr = E.respawnDelay;
        px = -100.0f; py = -100.0f; vx = 0.0f; vy = 0.0f;
    } else if (py < -1.0f || px < -1.0f || px > S.W + 1.0f) {        // улетела мимо -> в поток
        act = 0; tmr = E.respawnDelay;
        px = -100.0f; py = -100.0f; vx = 0.0f; vy = 0.0f;
    }

    opx = px; opy = py; ovx = vx; ovy = vy; oact = act; otmr = tmr; orcnt = rc;
    return btype;
}

__global__ void stepKernel(
    const float* ipx, const float* ipy, const float* ivx, const float* ivy,
    const int* iact, const int* itype, const float* itmr, const int* ircnt,
    float* opx, float* opy, float* ovx, float* ovy, int* oact, float* otmr, int* orcnt,
    int* dcount, int N, float dt, Scene S, Emit E)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float px, py, vx, vy, tmr; int act, rc;
    int b = simParticle(i, ipx, ipy, ivx, ivy, iact, itype, itmr, ircnt,
                        px, py, vx, vy, act, tmr, rc, N, dt, S, E);
    opx[i] = px; opy[i] = py; ovx[i] = vx; ovy[i] = vy;
    oact[i] = act; otmr[i] = tmr; orcnt[i] = rc;
    if (b >= 0) atomicAdd(&dcount[b], 1);
}

// CPU-эталон того же шага (для валидации детерминизма движка)
void cpuStep(const std::vector<float>& ipx, const std::vector<float>& ipy,
             const std::vector<float>& ivx, const std::vector<float>& ivy,
             const std::vector<int>& iact, const std::vector<int>& itype,
             const std::vector<float>& itmr, const std::vector<int>& ircnt,
             std::vector<float>& opx, std::vector<float>& opy,
             std::vector<float>& ovx, std::vector<float>& ovy,
             std::vector<int>& oact, std::vector<float>& otmr, std::vector<int>& orcnt,
             int count[2], int N, float dt, Scene S, Emit E)
{
    for (int i = 0; i < N; ++i) {
        float px, py, vx, vy, tmr; int act, rc;
        int b = simParticle(i, ipx.data(), ipy.data(), ivx.data(), ivy.data(),
                            iact.data(), itype.data(), itmr.data(), ircnt.data(),
                            px, py, vx, vy, act, tmr, rc, N, dt, S, E);
        opx[i] = px; opy[i] = py; ovx[i] = vx; ovy[i] = vy;
        oact[i] = act; otmr[i] = tmr; orcnt[i] = rc;
        if (b >= 0) count[b]++;
    }
}

static Seg makeSeg(float ax, float ay, float bx, float by, float signN) {
    Seg s; s.ax = ax; s.ay = ay; s.bx = bx; s.by = by;
    float dx = bx - ax, dy = by - ay;
    float L = std::sqrt(dx * dx + dy * dy);
    s.len = L; s.ux = dx / L; s.uy = dy / L;
    float nx = -s.uy, ny = s.ux;
    if (ny * signN < 0.0f) { nx = -nx; ny = -ny; }
    s.nx = nx; s.ny = ny;
    return s;
}

// ASCII-кадр сцены
void render(const std::vector<float>& px, const std::vector<float>& py,
            const std::vector<int>& act, const std::vector<int>& type,
            int N, Scene S, long long c0, long long c1, float t)
{
    int W = (int)S.W, H = (int)S.H;
    std::vector<char> g((size_t)W * H, ' ');
    auto put = [&](int x, int y, char c) { if (x >= 0 && x < W && y >= 0 && y < H) g[(size_t)y * W + x] = c; };

    for (float u = 0.0f; u <= 1.0f; u += 0.02f) {     // воронка
        put((int)(S.fL.ax + (S.fL.bx - S.fL.ax) * u), (int)(S.fL.ay + (S.fL.by - S.fL.ay) * u), '\\');
        put((int)(S.fR.ax + (S.fR.bx - S.fR.ax) * u), (int)(S.fR.ay + (S.fR.by - S.fR.ay) * u), '/');
    }
    for (float a = 0.0f; a < 6.2832f; a += 0.25f)     // сфера
        put((int)(S.cx + S.cR * std::cos(a)), (int)(S.cy + S.cR * std::sin(a)), 'O');
    for (int x = (int)(S.bx - S.bhx); x <= (int)(S.bx + S.bhx); ++x)   // куб
        for (int y = (int)(S.by - S.bhy); y <= (int)(S.by + S.bhy); ++y) put(x, y, '#');
    for (int x = (int)S.basX0; x <= (int)S.basX1; ++x) put(x, (int)S.basTopY, '='); // корзина

    for (int i = 0; i < N; ++i)
        if (act[i]) put((int)px[i], (int)py[i], type[i] == 0 ? 'a' : 'b');

    std::cout << "--- t = " << t << " s   basket: A=" << c0 << " B=" << c1
              << " (total " << (c0 + c1) << ") ---\n";
    for (int y = H - 1; y >= 0; --y) {
        std::string row(g.begin() + (size_t)y * W, g.begin() + (size_t)(y + 1) * W);
        std::cout << row << "\n";
    }
    std::cout << std::flush;
}

int main()
{
    // ---- сцена и предметы (это и есть «расстановка игрока») ----
    Scene S;
    S.W = 64; S.H = 40; S.gravity = 16.0f; S.partR = 0.45f; S.eObj = 0.5f;
    S.fL = makeSeg(6.0f, 18.0f, 27.0f, 5.0f, +1.0f);   // левая плоскость воронки
    S.fR = makeSeg(58.0f, 18.0f, 37.0f, 5.0f, +1.0f);  // правая плоскость воронки
    S.cx = 13.0f; S.cy = 22.0f; S.cR = 3.0f;           // сфера: толкает левый поток вправо
    S.bx = 45.0f; S.by = 20.0f; S.bhx = 3.0f; S.bhy = 2.0f; // куб: толкает правый поток влево
    S.basX0 = 27.0f; S.basX1 = 37.0f; S.basTopY = 5.0f;     // корзина по центру

    Emit E;
    E.topY = 39.0f; E.speed = 7.0f; E.posSpread = 2.5f; E.velSpread = 2.0f;
    E.e0x = 16.0f; E.e1x = 48.0f; E.respawnDelay = 0.2f;

    const int   N = 3000;
    const float dt = 1.0f / 120.0f;
    const float totalTime = 15.0f;
    const int   steps = (int)(totalTime / dt);
    const long long TARGET = 1200;     // X: цель за 15 с

    std::cout << "Particle game: 2 types, " << N << " particles, "
              << totalTime << " s, target = " << TARGET << " in basket\n";

    // ---- начальное состояние: все неактивны, эмиссия растянута по времени ----
    std::vector<float> px(N), py(N), vx(N, 0.0f), vy(N, 0.0f), tmr(N);
    std::vector<int>   act(N, 0), type(N), rcnt(N, 0);
    for (int i = 0; i < N; ++i) {
        type[i] = i & 1;
        px[i] = -100.0f; py[i] = -100.0f;
        tmr[i] = u01((unsigned)i * 2654435761u) * 2.0f;
    }

    {
        const int V = 80;
        std::vector<float> a_px = px, a_py = py, a_vx = vx, a_vy = vy, a_tmr = tmr;
        std::vector<int>   a_act = act, a_rcnt = rcnt;
        std::vector<float> b_px(N), b_py(N), b_vx(N), b_vy(N), b_tmr(N);
        std::vector<int>   b_act(N), b_rcnt(N);
        int cpuCount[2] = {0, 0};
        for (int s = 0; s < V; ++s) {
            cpuStep(a_px, a_py, a_vx, a_vy, a_act, type, a_tmr, a_rcnt,
                    b_px, b_py, b_vx, b_vy, b_act, b_tmr, b_rcnt, cpuCount, N, dt, S, E);
            a_px.swap(b_px); a_py.swap(b_py); a_vx.swap(b_vx); a_vy.swap(b_vy);
            a_act.swap(b_act); a_tmr.swap(b_tmr); a_rcnt.swap(b_rcnt);
        }
        // тот же прогон на GPU
        float *g_px, *g_py, *g_vx, *g_vy, *g_tmr, *o_px, *o_py, *o_vx, *o_vy, *o_tmr;
        int *g_act, *g_type, *g_rcnt, *o_act, *o_rcnt, *g_cnt;
        size_t fb = N * sizeof(float), ib = N * sizeof(int);
        gpuErrchk(cudaMalloc(&g_px, fb)); gpuErrchk(cudaMalloc(&g_py, fb));
        gpuErrchk(cudaMalloc(&g_vx, fb)); gpuErrchk(cudaMalloc(&g_vy, fb));
        gpuErrchk(cudaMalloc(&g_tmr, fb)); gpuErrchk(cudaMalloc(&o_px, fb));
        gpuErrchk(cudaMalloc(&o_py, fb)); gpuErrchk(cudaMalloc(&o_vx, fb));
        gpuErrchk(cudaMalloc(&o_vy, fb)); gpuErrchk(cudaMalloc(&o_tmr, fb));
        gpuErrchk(cudaMalloc(&g_act, ib)); gpuErrchk(cudaMalloc(&g_type, ib));
        gpuErrchk(cudaMalloc(&g_rcnt, ib)); gpuErrchk(cudaMalloc(&o_act, ib));
        gpuErrchk(cudaMalloc(&o_rcnt, ib)); gpuErrchk(cudaMalloc(&g_cnt, 2 * sizeof(int)));
        gpuErrchk(cudaMemcpy(g_px, px.data(), fb, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_py, py.data(), fb, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_vx, vx.data(), fb, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_vy, vy.data(), fb, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_tmr, tmr.data(), fb, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_act, act.data(), ib, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_type, type.data(), ib, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemcpy(g_rcnt, rcnt.data(), ib, cudaMemcpyHostToDevice));
        gpuErrchk(cudaMemset(g_cnt, 0, 2 * sizeof(int)));
        int threads = 256, blocks = (N + threads - 1) / threads;
        for (int s = 0; s < V; ++s) {
            stepKernel<<<blocks, threads>>>(g_px, g_py, g_vx, g_vy, g_act, g_type, g_tmr, g_rcnt,
                                            o_px, o_py, o_vx, o_vy, o_act, o_tmr, o_rcnt,
                                            g_cnt, N, dt, S, E);
            gpuErrchk(cudaPeekAtLastError());
            std::swap(g_px, o_px); std::swap(g_py, o_py); std::swap(g_vx, o_vx); std::swap(g_vy, o_vy);
            std::swap(g_act, o_act); std::swap(g_tmr, o_tmr); std::swap(g_rcnt, o_rcnt);
        }
        std::vector<float> chk_px(N), chk_py(N);
        gpuErrchk(cudaMemcpy(chk_px.data(), g_px, fb, cudaMemcpyDeviceToHost));
        gpuErrchk(cudaMemcpy(chk_py.data(), g_py, fb, cudaMemcpyDeviceToHost));
        float maxErr = 0.0f;
        for (int i = 0; i < N; ++i) {
            maxErr = std::max(maxErr, std::fabs(chk_px[i] - a_px[i]));
            maxErr = std::max(maxErr, std::fabs(chk_py[i] - a_py[i]));
        }
        std::cout << "Validation (CPU vs GPU, " << V << " steps) max pos error: " << maxErr << "\n\n";
        cudaFree(g_px); cudaFree(g_py); cudaFree(g_vx); cudaFree(g_vy); cudaFree(g_tmr);
        cudaFree(o_px); cudaFree(o_py); cudaFree(o_vx); cudaFree(o_vy); cudaFree(o_tmr);
        cudaFree(g_act); cudaFree(g_type); cudaFree(g_rcnt); cudaFree(o_act); cudaFree(o_rcnt);
        cudaFree(g_cnt);
    }

    // ---- основная игра: 15 с на GPU ----
    float *g_px, *g_py, *g_vx, *g_vy, *g_tmr, *o_px, *o_py, *o_vx, *o_vy, *o_tmr;
    int *g_act, *g_type, *g_rcnt, *o_act, *o_rcnt, *g_cnt;
    size_t fb = N * sizeof(float), ib = N * sizeof(int);
    gpuErrchk(cudaMalloc(&g_px, fb)); gpuErrchk(cudaMalloc(&g_py, fb));
    gpuErrchk(cudaMalloc(&g_vx, fb)); gpuErrchk(cudaMalloc(&g_vy, fb));
    gpuErrchk(cudaMalloc(&g_tmr, fb)); gpuErrchk(cudaMalloc(&o_px, fb));
    gpuErrchk(cudaMalloc(&o_py, fb)); gpuErrchk(cudaMalloc(&o_vx, fb));
    gpuErrchk(cudaMalloc(&o_vy, fb)); gpuErrchk(cudaMalloc(&o_tmr, fb));
    gpuErrchk(cudaMalloc(&g_act, ib)); gpuErrchk(cudaMalloc(&g_type, ib));
    gpuErrchk(cudaMalloc(&g_rcnt, ib)); gpuErrchk(cudaMalloc(&o_act, ib));
    gpuErrchk(cudaMalloc(&o_rcnt, ib)); gpuErrchk(cudaMalloc(&g_cnt, 2 * sizeof(int)));
    gpuErrchk(cudaMemcpy(g_px, px.data(), fb, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_py, py.data(), fb, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_vx, vx.data(), fb, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_vy, vy.data(), fb, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_tmr, tmr.data(), fb, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_act, act.data(), ib, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_type, type.data(), ib, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemcpy(g_rcnt, rcnt.data(), ib, cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemset(g_cnt, 0, 2 * sizeof(int)));

    int threads = 256, blocks = (N + threads - 1) / threads;
    int renderEvery = (int)(2.5f / dt);

    cudaEvent_t evS, evE;
    gpuErrchk(cudaEventCreate(&evS)); gpuErrchk(cudaEventCreate(&evE));
    gpuErrchk(cudaEventRecord(evS));

    for (int s = 0; s < steps; ++s) {
        stepKernel<<<blocks, threads>>>(g_px, g_py, g_vx, g_vy, g_act, g_type, g_tmr, g_rcnt,
                                        o_px, o_py, o_vx, o_vy, o_act, o_tmr, o_rcnt,
                                        g_cnt, N, dt, S, E);
        gpuErrchk(cudaPeekAtLastError());
        std::swap(g_px, o_px); std::swap(g_py, o_py); std::swap(g_vx, o_vx); std::swap(g_vy, o_vy);
        std::swap(g_act, o_act); std::swap(g_tmr, o_tmr); std::swap(g_rcnt, o_rcnt);

        if (s % renderEvery == 0) {
            gpuErrchk(cudaMemcpy(px.data(), g_px, fb, cudaMemcpyDeviceToHost));
            gpuErrchk(cudaMemcpy(py.data(), g_py, fb, cudaMemcpyDeviceToHost));
            gpuErrchk(cudaMemcpy(act.data(), g_act, ib, cudaMemcpyDeviceToHost));
            int cnt[2]; gpuErrchk(cudaMemcpy(cnt, g_cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
            render(px, py, act, type, N, S, cnt[0], cnt[1], s * dt);
        }
    }

    gpuErrchk(cudaEventRecord(evE)); gpuErrchk(cudaEventSynchronize(evE));
    float gpuMs = 0.0f; gpuErrchk(cudaEventElapsedTime(&gpuMs, evS, evE));

    int final[2]; gpuErrchk(cudaMemcpy(final, g_cnt, 2 * sizeof(int), cudaMemcpyDeviceToHost));
    long long total = (long long)final[0] + final[1];

    std::cout << "\n================ RESULT ================\n";
    std::cout << "Basket: type A = " << final[0] << ", type B = " << final[1]
              << ", total = " << total << "\n";
    std::cout << "Target X = " << TARGET << " -> " << (total >= TARGET ? "WIN" : "LOSE") << "\n";
    std::cout << "Simulated " << totalTime << " s in " << gpuMs << " ms wall (GPU)\n";

    cudaFree(g_px); cudaFree(g_py); cudaFree(g_vx); cudaFree(g_vy); cudaFree(g_tmr);
    cudaFree(o_px); cudaFree(o_py); cudaFree(o_vx); cudaFree(o_vy); cudaFree(o_tmr);
    cudaFree(g_act); cudaFree(g_type); cudaFree(g_rcnt); cudaFree(o_act); cudaFree(o_rcnt);
    cudaFree(g_cnt);
    cudaEventDestroy(evS); cudaEventDestroy(evE);
    return 0;
}
