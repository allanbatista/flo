# Flo: Fast Bevy Renderers (Vulkan/ash + OpenGL/glow)

Crate name: **`flo`**. Plugins: **`FloRenderPlugin`** (drop-in) and **`FloPlugin`** (bootstrap for the examples).

## Drop-in usage (existing Bevy app)

Keep your `DefaultPlugins` configuration; only wgpu drawing is disabled:

```rust
use bevy::prelude::*;
use bevy::render::{settings::WgpuSettings, RenderPlugin};
use flo::FloRenderPlugin;

App::new()
    .add_plugins(DefaultPlugins.set(RenderPlugin {
        render_creation: WgpuSettings { backends: None, ..default() }.into(),
        ..default()
    }))
    .add_plugins(FloRenderPlugin::default())
    .run();
```

Shaders are embedded in the binary — no files to ship. See `examples/drop_in.rs`
and `examples/drop_in_egui.rs` (bevy_egui UI painted by flo).

### Supported (parity with Bevy's StandardMaterial forward path)

- `Mesh3d` + `StandardMaterial`: base color/metallic-roughness/normal/occlusion/emissive
  textures, all alpha modes (Opaque / Mask / Blend / Premultiplied / Add / Multiply with
  Bevy's exact blend states and back-to-front sort), unlit, `double_sided` / `cull_mode`,
  vertex colors, per-image samplers (`ImageSampler`: nearest/linear, clamp/repeat/mirror)
- Lights: directional / point / spot (up to 16), `GlobalAmbientLight` + per-camera
  `AmbientLight`, ACES-fitted tonemap, `Exposure`, `DistanceFog` (linear/exp/exp²/
  atmospheric + directional inscattering), reverse-Z depth like Bevy
- Shadows: directional and spot maps (2048², PCF 3×3), `shadow_maps_enabled`,
  `NotShadowCaster` / `NotShadowReceiver`, `CascadeShadowConfig` max distance
- MSAA 4× (Bevy's default; `Msaa::Off` honored), window resize / swapchain recreation
- `Visibility` / `InheritedVisibility`, `ClearColor` / `ClearColorConfig`, active camera by `order`
- CPU skinning (`SkinnedMesh`), `FloDynamicMesh` (per-frame geometry), `FloSurface` (color
  override for meshes without `StandardMaterial`)
- bevy_egui: add `EguiPlugin` normally; flo paints `EguiRenderOutput` on top of the scene

Not drawn (warned once at runtime): `bevy_ui`/2D/sprites, custom WGSL materials,
multiple cameras/windows, post-processing, point-light shadows (cube maps).

### Performance

`grapes_1000` (1000 textured instanced meshes, MSAA 4×, release, no vsync, same machine):

| Renderer | FPS | Frame time |
|----------|----:|-----------:|
| Bevy wgpu (nativo) | ~451 | 2.22 ms |
| **flo Vulkan** | **~779** | **1.28 ms** |
| **flo OpenGL** | **~792** | **1.26 ms** |

Static meshes are GPU-cached and drawn instanced, grouped by (mesh, material);
per-frame data goes in a single UBO.

## Example harness

One example scene → two engines:

| Env | Meaning |
|-----|---------|
| `BACKEND=flo` (default) | Flo plugin extracts Bevy `Mesh3d` / lights / camera → Vulkan or OpenGL |
| `BACKEND=bevy` | Stock Bevy wgpu / PBR |
| `FLO_BACKEND=auto\|vulkan\|opengl` | GPU API when `BACKEND=flo` (default auto → Vulkan if feature on) |

```bash
BACKEND=bevy cargo run --release --example cube
BACKEND=flo  cargo run --release --example cube
FLO_BACKEND=opengl BACKEND=flo cargo run --release --example triangle

cargo run --release --example wireframe_cube
cargo run --release --example grapes
cargo run --release --example grapes_1000
cargo run --release --example aula
cargo run --release --example fluid_sim
cargo run --release --example mannequin_animation
cargo run --release --example egui
```

Examples only spawn Bevy ECS scenes + `FloPlugin`. Render choice lives in the plugin.

**Parity goal:** same Bevy ECS scene; Flo implements **Bevy-compatible** algorithms (not Blinn-Phong hacks):

- GGX + Smith G + Schlick F (from Bevy/Filament `pbr_lighting`)
- Multi-light: 1× directional (`color×illuminance`) + 1× point (`I/4π` + range attenuation)
- Ambient: `GlobalAmbientLight` color×brightness (default brightness 80)
- Exposure: Bevy `Exposure::BLENDER` (`ev100=9.7`)
- Maps: base (sRGB), MR + normal + AO (**linear**); tangents for normal mapping
- Tonemap: ACES fitted (LUT-free). Stock Bevy uses TonyMcMapface by default — for closer A/B set `Tonemapping::AcesFitted` on the camera

Vulkan and OpenGL Flo share `shaders/common/pbr_lighting.glsl` + `tonemap.glsl`.

| Example | Flo path |
|---------|----------|
| triangle, cube | PBR / unlit |
| wireframe_cube | LineList + PBR shader |
| grapes, grapes_1000, aula | full StandardMaterial maps |
| fluid_sim | walls PBR; water/sky `FloSurface` |
| mannequin_animation | CPU skin + PBR |
| egui | 3D only on Flo; UI → `BACKEND=bevy` |

Set `BEVY_ASSET_ROOT` if assets fail outside `cargo run`.

```toml
# Cargo.toml (consumer)
flo = { git = "https://github.com/allanbatista/flo", features = ["vulkan", "opengl"] }
# or path = "../flo"
```

```rust
use flo::prelude::*;

fn main() {
    App::new()
        .add_plugins(FloPlugin::default()) // BACKEND + FLO_BACKEND from env
        .run();
}
```

Not published to crates.io yet. PRs and stars appreciated.

## Motivation

I like Bevy but I've replaced the WGPU renderer with a Vulkan/ash renderer because:

- I want it fast and beautiful (hardware raytracing + lower CPU/GPU overhead)
- I don't care about exporting to web
- Ash is up-to-date with Vulkan, while WGPU is unstable and doesn't have the latest Vulkan features
- Tiny Glade is a successful example using Bevy + Vulkan/ash, no other comparable game using the default Bevy renderer

My [colony simulation game](https://www.youtube.com/watch?v=xsxvuzM5Oyg), which is the main use case for the engine, does lots of real-time procedural generation/animation and raytracing. I'm running into performance issues with my prototype and I've identified the renderer as the bottleneck. So I want to optimize the renderer to let players in my game do crazier things.

## Setup

### Linux (Debian/Ubuntu)

Instale as dependências nativas:

```bash
sudo apt update
sudo apt install build-essential clang pkg-config libudev-dev libasound2-dev libvulkan-dev vulkan-tools
```

O projeto usa Rust `nightly` (definido em [rust-toolchain.toml](rust-toolchain.toml)); instale-o com `rustup toolchain install nightly` se necessário. O linker padrão é `clang`; `mold` não é necessário.

Compile e execute o exemplo básico:

```bash
cargo build --release --example triangle
cargo run --release --example triangle
```

Instale `glslc` ou `glslangValidator` somente ao modificar shaders.

#### For Windows Users Only:

Delete the [rust-toolchain.toml](rust-toolchain.toml) file. Also, if you installed the lld linker, keep [.cargo/config.toml](.cargo/config.toml) but delete all content except for the bottom 2 lines. 

```
[target.x86_64-pc-windows-msvc]
linker = "rust-lld.exe"
```

## Examples

You can watch these examples running on the Steam Deck in [this video](https://www.youtube.com/watch?v=y1m30oOksmI).  

Flo is simpler, uglier, and harder to to use than the wgpu renderer, so these benchmarks aren’t a fair comparison. However, the FPS loss from improving this project will partially be offset by making the pipeline multi-threaded. It's currently single-threaded for simplicity.

| Example | Command | Description |
|---------|---------|-------------|
| **Triangle** | `BACKEND=flo\|bevy cargo run --release --example triangle` | Red unlit triangle (scene parity MVP) |
| **Cube** | `BACKEND=flo\|bevy cargo run --release --example cube` | Rotating lit cube (scene parity MVP) |
| **Wireframe Cube** | `cargo run --release --example wireframe_cube` | LineList wireframe cube |
| **Grapes** | `cargo run --release --example grapes` | GLB textured grapes |
| **Grapes 1000** | `cargo run --release --example grapes_1000` | 1000 grapes instances |
| **Fluid Sim** | `cargo run --release --example fluid_sim` | Interactive water + custom materials |
| **Aula** | `cargo run --release --example aula` | Classroom glTF scene |
| **Mannequin Animation** | `cargo run --release --example mannequin_animation` | Skinned mesh animation |
| **Egui** | `cargo run --release --example egui` | bevy_egui overlay |
| **GLB Inspector** | `cargo run --release --example inspect_glb assets/<model>.glb` | GLB debug tool |

Historical Steam Deck FPS numbers lived on the dual `*_bevy` examples; re-benchmark with `BACKEND=flo` vs `BACKEND=bevy` on the unified scenes.

## Modifying GLSL Shaders

When running an example after changing a GLSL shader, compile the shaders first:
- **Linux**: `./compile_shaders.sh`
- **Windows**: `powershell -ExecutionPolicy Bypass -File compile_shaders.ps1`

## Vulkan Rendering Architecture

### Unified Pipeline Design

This renderer uses a **unified pipeline approach** where a single graphics pipeline handles multiple object types through runtime configuration rather than switching between specialized pipelines.

```text
┌─────────────────────────────────────────────────────────────┐
│                      Game Application                       │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                         Bevy ECS                            │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                 VulkanRenderer (UNIFIED)                    │
│               (vulkan_renderer_unified.rs)                  │
├─────────────────────────────────────────────────────────────┤
│  SINGLE PIPELINE APPROACH                                   │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  Created ONCE during initialization                 │    |
│  │  Bound ONCE per frame to command buffer             │    |
│  │  • Handles textured meshes                          │    │
│  │  • Handles untextured meshes                        │    │
│  │  • Handles instanced rendering                      │    │
│  │  • Handles texture arrays                           │    │
│  │  • Runtime behavior via push constants/descriptors  │    │
│  └─────────────────────────────────────────────────────┘    │
│                                                             │
│  Configuration Per Object:                                  │
│  ┌─────────────────────────────────────────────────────┐    │
│  │ • Push Constants → MVP matrices, instance data      │    │
│  │ • Descriptor Sets → Textures, samplers              │    │
│  │ • Vertex Buffers → Mesh geometry                    │    │
│  │ • Draw Commands → Index count, instance count       │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                      Vulkan/Ash Layer                       │
│                  (Low-level Vulkan Bindings)                │
├─────────────────────────────────────────────────────────────┤
│  Command Buffer Recording (Per Frame):                      │
│  ┌─────────────────────────────────────────────────────┐    │
│  │  1. vkCmdBindPipeline() ← Bind ONCE per frame       │    │
│  │  2. For each object:                                │    │
│  │     • vkCmdPushConstants(transform_matrix)          │    │
│  │     • vkCmdBindDescriptorSets(textures)             │    │
│  │     • vkCmdBindVertexBuffers(mesh_data)             │    │
│  │     • vkCmdDrawIndexed(vertices, indices)           │    │
│  │  3. vkQueueSubmit() ← Execute all commands          │    │
│  │                                                     │    │
│  │  Pipeline Creation: ONCE during app startup         │    │
│  │  Pipeline Binding: ONCE per frame                   │    │
│  │  Object Rendering: Many times per frame             │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│                    GPU EXECUTION                            │
│           (NVIDIA RTX / AMD RDNA / Intel Arc)               │
├─────────────────────────────────────────────────────────────┤
│  PIPELINE RUNS CONTINUOUSLY (Assembly Line Model)           │
│                                                             │
│  ┌──────────────────────────┐  ┌─────────────────────────┐  │
│  │   Vertex Shader Stage    │→ │  Fragment Shader Stage  │  │
│  │  • Process vertices      │  │  • Render pixels        │  │
│  │  • Apply MVP matrices    │  │  • Sample textures      │  │
│  │  • Handle instancing     │  │  • Calculate lighting   │  │
│  │  • Different mesh types  │  │  • Different materials  │  │
│  │                          │  │                         │  │
│  │  Pipeline stays active   │  │  Continuous processing  │  │
│  │  while processing all    │  │  of different object    │  │
│  │  object types            │  │  types                  │  │
│  └──────────────────────────┘  └─────────────────────────┘  │
│                                                             │
│  Key Concept: Same shaders process different data           │
│  Objects differentiated by uniforms, not pipelines          │
└─────────────────────────────────────────────────────────────┘
```
