// The render child's scene on Filament itself, drawing what Open3D 0.19's
// OffscreenRenderer draws: the same Filament 1.9.19 libraries, material, light
// map, tone curve and view settings (FilamentView.cpp, FilamentScene.cpp and
// TriangleMeshBuffers.cpp in Open3D are where each value below comes from).
//
// It is faster because it keeps what render_to_image builds again for every
// image (renderer, view, swap chain, colour table), and uploads 24 bytes a
// vertex instead of 48 plus an index buffer.
//
// The C face is src/filament_scene.py's; build_filament.py compiles it.
// Compiled against libstdc++ while Filament is libc++, so nothing from std::
// may cross into a Filament call.
#include <backend/PixelBufferDescriptor.h>
#include <filament/Box.h>
#include <filament/Camera.h>
#include <filament/ColorGrading.h>
#include <filament/Engine.h>
#include <filament/IndexBuffer.h>
#include <filament/IndirectLight.h>
#include <filament/LightManager.h>
#include <filament/Material.h>
#include <filament/MaterialInstance.h>
#include <filament/RenderableManager.h>
#include <filament/Renderer.h>
#include <filament/Scene.h>
#include <filament/SwapChain.h>
#include <filament/Texture.h>
#include <filament/TextureSampler.h>
#include <filament/TransformManager.h>
#include <filament/VertexBuffer.h>
#include <filament/View.h>
#include <filament/Viewport.h>
#include <geometry/SurfaceOrientation.h>
#include <image/KtxBundle.h>
#include <image/KtxUtility.h>
#include <math/mat4.h>
#include <utils/EntityManager.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

using namespace filament;
using namespace filament::math;
using utils::Entity;

extern "C" backend::Platform* CreateEGLHeadlessPlatform();

namespace {

constexpr int THREADS = 4;
constexpr uint32_t CHUNK = 16384;          // triangles a thread prepares at once
constexpr uint32_t FIRST_INDICES = 3 << 20;

thread_local std::string last_error;

// Not std::runtime_error: both C++ runtimes are loaded and both define it, and a
// catch by type may compare one's with the other's.
struct Failed { std::string why; };

struct Mesh {
    Entity entity;
    VertexBuffer* vertices = nullptr;
    std::shared_ptr<IndexBuffer> indices;
};

struct Rig {
    Engine* engine;
    Renderer* renderer;
    Scene* scene;
    View* view;
    Camera* camera;
    SwapChain* swap_chain;
    MaterialInstance* clay;
    Entity sun;
    // 0, 1, 2, ... for every mesh: a triangle soup needs no other index buffer.
    // Replaced by a longer one when a mesh outgrows it; the last mesh drawn
    // through the old one frees it.
    std::shared_ptr<IndexBuffer> indices;
    uint32_t size;
};

void release(void* p, size_t, void*) { free(p); }

template <typename T>
T* allocate(size_t n) {
    auto* p = static_cast<T*>(malloc(n * sizeof(T)));
    if (!p) throw Failed{"out of memory"};
    return p;
}

std::vector<char> read(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw Failed{"cannot read " + path};
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Material* material(Engine& engine, const std::string& path) {
    auto package = read(path);
    auto* m = Material::Builder().package(package.data(), package.size()).build(engine);
    if (!m) throw Failed{"Filament refused the material " + path};
    return m;
}

Texture* pixel(Engine& engine, uint8_t r, uint8_t g, uint8_t b) {
    auto* p = allocate<uint8_t>(4);
    const uint8_t rgba[] = {r, g, b, 255};
    memcpy(p, rgba, 4);
    auto* t = Texture::Builder().width(1).height(1).levels(1)
                      .format(Texture::InternalFormat::RGBA8)
                      .sampler(Texture::Sampler::SAMPLER_2D).build(engine);
    t->setImage(engine, 0, Texture::PixelBufferDescriptor(
            p, 4, Texture::Format::RGBA, Texture::Type::UBYTE, release));
    return t;
}

std::shared_ptr<IndexBuffer> counting_indices(Engine& engine, uint32_t n) {
    auto* values = allocate<uint32_t>(n);
    for (uint32_t i = 0; i < n; i++) values[i] = i;
    auto* buffer = IndexBuffer::Builder().indexCount(n)
                           .bufferType(IndexBuffer::IndexType::UINT).build(engine);
    buffer->setBuffer(engine, {values, n * sizeof(uint32_t), release});
    return {buffer, [&engine](IndexBuffer* b) { engine.destroy(b); }};
}

// A white quad over the whole frame. Open3D draws its background this way, so
// the white goes through the tone curve with everything else.
void add_background(Rig& rig, const std::string& resources, Texture* white) {
    Engine& engine = *rig.engine;
    auto* m = material(engine, resources + "/unlitBackground.filamat")->createInstance();
    m->setParameter("baseColor", RgbaType::sRGB, float4{1.0f});
    m->setParameter("aspectRatio", 0.0f);
    m->setParameter("yOrigin", 1.0f);
    m->setParameter("albedo", white, TextureSampler(TextureSampler::MagFilter::LINEAR));

    static const float corners[] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0};
    static const float tangents[] = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1};
    static const float grey[] = {.5, .5, .5, 1, .5, .5, .5, 1, .5, .5, .5, 1, .5, .5, .5, 1};
    static const float uvs[8] = {};
    static const uint32_t order[] = {0, 1, 2, 0, 2, 3};
    using Type = VertexBuffer::AttributeType;
    auto* vertices = VertexBuffer::Builder().bufferCount(4).vertexCount(4)
            .attribute(VertexAttribute::POSITION, 0, Type::FLOAT3)
            .attribute(VertexAttribute::TANGENTS, 1, Type::FLOAT4)
            .normalized(VertexAttribute::TANGENTS)
            .attribute(VertexAttribute::CUSTOM0, 1, Type::FLOAT4)
            .attribute(VertexAttribute::COLOR, 2, Type::FLOAT4)
            .attribute(VertexAttribute::UV0, 3, Type::FLOAT2).build(engine);
    vertices->setBufferAt(engine, 0, {corners, sizeof corners});
    vertices->setBufferAt(engine, 1, {tangents, sizeof tangents});
    vertices->setBufferAt(engine, 2, {grey, sizeof grey});
    vertices->setBufferAt(engine, 3, {uvs, sizeof uvs});
    auto* indices = IndexBuffer::Builder().indexCount(6)
                            .bufferType(IndexBuffer::IndexType::UINT).build(engine);
    indices->setBuffer(engine, {order, sizeof order});

    Entity quad = utils::EntityManager::get().create();
    RenderableManager::Builder(1).boundingBox({{0, 0, 0}, {1, 1, 1}})
            .geometry(0, RenderableManager::PrimitiveType::TRIANGLES, vertices, indices)
            .material(0, m).castShadows(false).receiveShadows(false)
            .priority(0).culling(false).build(engine, quad);
    rig.scene->addEntity(quad);
}

void add_lights(Rig& rig, const std::string& resources, float sun, float fill) {
    Engine& engine = *rig.engine;
    auto file = read(resources + "/default_ibl.ktx");
    auto* map = new image::KtxBundle(reinterpret_cast<const uint8_t*>(file.data()),
                                     uint32_t(file.size()));
    float3 harmonics[9];
    if (!map->getSphericalHarmonics(harmonics))
        throw Failed{"default_ibl.ktx has no spherical harmonics"};
    auto* reflections = image::ktx::createTexture(&engine, map, false);   // frees `map`
    rig.scene->setIndirectLight(IndirectLight::Builder().reflections(reflections)
            .irradiance(3, harmonics).intensity(fill).build(engine));

    rig.sun = utils::EntityManager::get().create();
    LightManager::Builder(LightManager::Type::SUN).direction({0, 0, 1}).color({1, 1, 1})
            .intensity(sun).falloff(10.0f).castShadows(true).build(engine, rig.sun);
    rig.scene->addEntity(rig.sun);
}

Rig* open(const std::string& resources, uint32_t size, float grey, float sun, float fill) {
    auto* rig = new Rig{};
    rig->size = size;
    rig->engine = Engine::create(Engine::Backend::OPENGL, CreateEGLHeadlessPlatform());
    if (!rig->engine) throw Failed{"Filament found no OpenGL device"};
    Engine& engine = *rig->engine;
    rig->renderer = engine.createRenderer();
    rig->scene = engine.createScene();
    rig->swap_chain = engine.createSwapChain(size, size, SwapChain::CONFIG_READABLE);

    rig->camera = engine.createCamera(utils::EntityManager::get().create());
    View& view = *(rig->view = engine.createView());
    view.setCamera(rig->camera);
    view.setScene(rig->scene);
    view.setViewport({0, 0, size, size});
    view.setSampleCount(4);
    view.setAntiAliasing(View::AntiAliasing::FXAA);
    view.setShadowingEnabled(true);
    view.setPostProcessingEnabled(true);
    View::AmbientOcclusionOptions occlusion;
    occlusion.enabled = true;
    view.setAmbientOcclusionOptions(occlusion);
    view.setColorGrading(ColorGrading::Builder()
            .quality(ColorGrading::QualityLevel::HIGH)
            .toneMapping(ColorGrading::ToneMapping::UCHIMURA).build(engine));

    auto* white = pixel(engine, 255, 255, 255);
    auto* flat = pixel(engine, 127, 127, 255);
    TextureSampler sampler(TextureSampler::MagFilter::LINEAR);
    auto* lit = material(engine, resources + "/defaultLit.filamat");
    auto* clay = rig->clay = lit->createInstance();
    // Open3D gives an uncoloured mesh 0.5 grey vertices under its base colour.
    // The vertices here are white, so the half goes in the base colour.
    clay->setParameter("baseColor", RgbType::LINEAR, float3{0.5f * grey});
    clay->setParameter("pointSize", 3.0f);
    clay->setParameter("baseRoughness", 1.0f);
    clay->setParameter("baseMetallic", 0.0f);
    clay->setParameter("reflectance", 0.5f);
    clay->setParameter("clearCoat", 0.0f);
    clay->setParameter("clearCoatRoughness", 0.0f);
    clay->setParameter("anisotropy", 0.0f);
    for (auto* name : {"albedo", "ao_rough_metalMap", "reflectanceMap", "anisotropyMap"})
        clay->setParameter(name, white, sampler);
    clay->setParameter("normalMap", flat, sampler);

    add_lights(*rig, resources, sun, fill);
    add_background(*rig, resources, white);
    engine.flushAndWait();
    return rig;
}

float3 flat_normal(const float3* v) {
    const double3 n = cross(double3(v[1]) - double3(v[0]), double3(v[2]) - double3(v[0]));
    const double l = length(n);
    return l > 0 ? float3(n / l) : float3{0, 0, 1};        // no area, so never drawn
}

void remove(Rig& rig, Mesh* mesh) {
    rig.engine->destroy(mesh->entity);                      // before its buffers
    utils::EntityManager::get().destroy(mesh->entity);
    rig.engine->destroy(mesh->vertices);
    delete mesh;
}

// `corners` is n triangles of three float3; `normals` the same shape, or null
// for a mesh whose corners take their own triangle's.
Mesh* add(Rig& rig, const float3* corners, const float3* normals, uint32_t n) {
    Engine& engine = *rig.engine;
    if (n > UINT32_MAX / 3) throw Failed{"more triangles than an index buffer counts"};
    const uint32_t nv = 3 * n;
    // position, then tangent frame as a packed quaternion, then white. The UVs
    // read the white too: every texture is one pixel.
    auto* positions = allocate<float3>(nv);
    auto* frames = allocate<short4>(nv);
    auto* colors = allocate<uint32_t>(nv);
    float lx = INFINITY, ly = INFINITY, lz = INFINITY;
    float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
#pragma omp parallel for schedule(static) num_threads(THREADS) \
        reduction(min : lx, ly, lz) reduction(max : hx, hy, hz)
    for (uint32_t start = 0; start < n; start += CHUNK) {
        const uint32_t count = std::min(CHUNK, n - start);
        const float3* v = corners + 3 * size_t(start);
        for (uint32_t i = 0; i < 3 * count; i++) {
            lx = std::min(lx, v[i].x); hx = std::max(hx, v[i].x);
            ly = std::min(ly, v[i].y); hy = std::max(hy, v[i].y);
            lz = std::min(lz, v[i].z); hz = std::max(hz, v[i].z);
        }
        memcpy(positions + 3 * size_t(start), v, 3 * count * sizeof(float3));
        memset(colors + 3 * size_t(start), 0xff, 3 * count * sizeof(uint32_t));
        short4* out = frames + 3 * size_t(start);
        auto orient = [](const float3* from, uint32_t m, short4* to) {
            std::unique_ptr<geometry::SurfaceOrientation> frame(
                    geometry::SurfaceOrientation::Builder().vertexCount(m).normals(from).build());
            frame->getQuats(to, m);
        };
        if (normals) {
            orient(normals + 3 * size_t(start), 3 * count, out);
        } else {
            std::vector<float3> flat(count);
            std::vector<short4> quats(count);
            for (uint32_t t = 0; t < count; t++) flat[t] = flat_normal(v + 3 * t);
            orient(flat.data(), count, quats.data());
            for (uint32_t t = 0; t < count; t++) std::fill_n(out + 3 * t, 3, quats[t]);
        }
    }

    auto mesh = std::make_unique<Mesh>();
    using Type = VertexBuffer::AttributeType;
    mesh->vertices = VertexBuffer::Builder().bufferCount(3).vertexCount(nv)
            .attribute(VertexAttribute::POSITION, 0, Type::FLOAT3)
            .attribute(VertexAttribute::TANGENTS, 1, Type::SHORT4)
            .normalized(VertexAttribute::TANGENTS)
            .attribute(VertexAttribute::COLOR, 2, Type::UBYTE4)
            .normalized(VertexAttribute::COLOR)
            .attribute(VertexAttribute::UV0, 2, Type::SHORT2).build(engine);
    mesh->vertices->setBufferAt(engine, 0, {positions, nv * sizeof(float3), release});
    mesh->vertices->setBufferAt(engine, 1, {frames, nv * sizeof(short4), release});
    mesh->vertices->setBufferAt(engine, 2, {colors, nv * sizeof(uint32_t), release});
    if (!rig.indices || rig.indices->getIndexCount() < nv)
        rig.indices = counting_indices(engine, std::max(nv, FIRST_INDICES));
    mesh->indices = rig.indices;

    Box box;
    box.set({lx, ly, lz}, {hx, hy, hz});
    if (box.isEmpty())                                      // as Open3D does
        box.set(float3{lx, ly, lz} - 0.1f, float3{hx, hy, hz} + 0.1f);
    mesh->entity = utils::EntityManager::get().create();
    const auto built = RenderableManager::Builder(1).boundingBox(box)
            .geometry(0, RenderableManager::PrimitiveType::TRIANGLES,
                      mesh->vertices, mesh->indices.get(), 0, 0, nv - 1, nv)
            .material(0, rig.clay).castShadows(true).receiveShadows(true)
            .build(engine, mesh->entity);
    if (built != RenderableManager::Builder::Success) {
        remove(rig, mesh.release());
        throw Failed{"Filament refused the mesh"};
    }
    return mesh.release();
}

// Each shot is center, eye, up, sun direction (three doubles each), then far.
void shoot(Rig& rig, Mesh* mesh, const double* turn, double fov, double near,
           const double* shots, uint32_t n, uint8_t* pixels) {
    Engine& engine = *rig.engine;
    auto& transforms = engine.getTransformManager();
    const auto* r = turn;
    transforms.setTransform(transforms.getInstance(mesh->entity),
            mat4f(mat4f::row_major_init{
                float(r[0]), float(r[1]), float(r[2]), 0,
                float(r[3]), float(r[4]), float(r[5]), 0,
                float(r[6]), float(r[7]), float(r[8]), 0,
                0, 0, 0, 1}));
    // Also when a frame throws: the next mesh must not share the scene with this
    // one, and no read may still be on its way into `pixels`.
    struct Shown {
        Rig& rig;
        Entity entity;
        Shown(Rig& r, Entity e) : rig(r), entity(e) { rig.scene->addEntity(entity); }
        ~Shown() { rig.scene->remove(entity); rig.engine->flushAndWait(); }
    } shown(rig, mesh->entity);
    auto& lights = engine.getLightManager();
    auto vec = [](const double* p) { return float3(p[0], p[1], p[2]); };
    const size_t frame = size_t(rig.size) * rig.size * 3;
    for (uint32_t i = 0; i < n; i++) {
        const double* s = shots + 13 * i;
        rig.camera->setProjection(fov, 1.0, near, s[12], Camera::Fov::VERTICAL);
        rig.camera->setModelMatrix(mat4f::lookAt(vec(s + 3), vec(s), vec(s + 6)));
        lights.setDirection(lights.getInstance(rig.sun), vec(s + 9));
        // False means a display would rather skip this frame. There is none.
        rig.renderer->beginFrame(rig.swap_chain);
        rig.renderer->render(rig.view);
        rig.renderer->readPixels(0, 0, rig.size, rig.size, backend::PixelBufferDescriptor(
                pixels + frame * i, frame, backend::PixelDataFormat::RGB,
                backend::PixelDataType::UBYTE));
        rig.renderer->endFrame();
    }
}

template <typename F>
auto guarded(F&& f) -> decltype(f()) {
    try {
        return f();
    } catch (const Failed& e) {
        last_error = e.why;
    } catch (...) {
        last_error = "Filament panicked (its message is on stderr)";
    }
    return {};
}

}  // namespace

#define API extern "C" __attribute__((visibility("default")))

API const char* fs_error() { return last_error.c_str(); }

API Rig* fs_open(const char* resources, uint32_t size, float grey, float sun, float fill) {
    return guarded([&] { return open(resources, size, grey, sun, fill); });
}

API Mesh* fs_add(Rig* rig, const float* corners, const float* normals, uint32_t n) {
    return guarded([&] {
        return add(*rig, reinterpret_cast<const float3*>(corners),
                   reinterpret_cast<const float3*>(normals), n);
    });
}

API bool fs_remove(Rig* rig, Mesh* mesh) {
    return guarded([&] { remove(*rig, mesh); return true; });
}

API bool fs_shoot(Rig* rig, Mesh* mesh, const double* turn, double fov, double near,
                  const double* shots, uint32_t n, uint8_t* pixels) {
    return guarded([&] { shoot(*rig, mesh, turn, fov, near, shots, n, pixels); return true; });
}
