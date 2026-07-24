# Plano de execução — paridade funcional e visual flo × Bevy 0.19

Plano faseado para implementar TUDO de `PARITY.md` (Tiers 1–3 + os itens de
Tier 4 que são paridade real: multi-câmera e render-to-texture). Escrito para
handover: cada fase é autocontida, com tasks prescritivas e validação
mecânica. **Não pular a Fase 0** — ela cria o harness que valida as demais.

Fora do contrato (não implementar; documentado no apêndice): `bevy_ui`/2D/
texto, `Material` WGSL customizado, multi-janela, deferred/meshlets.

---

## Como trabalhar neste repositório (ler antes de qualquer fase)

**Arquitetura.** `FloRenderPlugin` (src/plugin.rs) agenda `flo_render_scene`
(src/backend/scene_render.rs) em `Last`. Esse arquivo contém: extração
(queries Bevy → `ExtractedFrame`), e os dois backends (`VulkanScene`,
`OpenGlScene`) no mesmo arquivo. Shaders em `shaders/` (GLSL 450 p/ Vulkan)
e `shaders/opengl/` (GLSL 330), com includes comuns em `shaders/common/`.

**Regras que NÃO podem ser violadas:**

1. **FrameData**: o struct Rust `FrameData` (scene_render.rs) espelha o UBO
   `FrameData` de `shaders/common/scene_frame.glsl` byte a byte (std140).
   Só usar `vec4`/`mat4` (nunca `vec3` solto). Alterou um → altera o outro
   e o `empty_frame()`.
2. **Shaders embutidos**: após editar `shaders/scene.vert|frag` ou
   `shaders/shadow.frag`, recompilar SPIR-V (glslc não existe nesta máquina):
   ```bash
   glslangValidator -V -Ishaders shaders/scene.vert -o shaders/scene.vert.spv
   glslangValidator -V -Ishaders shaders/scene.frag -o shaders/scene.frag.spv
   ```
   Os `.spv` são commitados e embutidos via `include_bytes!`. O GLSL do GL é
   embutido via `include_str!` com expansão própria de `#include`: novo
   arquivo em `shaders/common/` exige registrar em `embedded_include()`
   (src/backend/opengl/shader.rs).
3. **Convenções de profundidade**: cena usa reverse-Z (projeções infinitas
   do Bevy): compare `GREATER_OR_EQUAL`, clear 0.0. Passes de sombra usam
   Z direto: `LESS`, clear 1.0.
4. **Convenções de eixo Y (Vulkan)**: a projeção da cena e as matrizes de
   luz dos shadow passes levam flip de Y (`flip_y` em `VulkanScene::draw`);
   front face `COUNTER_CLOCKWISE`; no frag, UV de shadow map é
   `(0.5+0.5x, 0.5-0.5y)` no Vulkan e `ndc*0.5+0.5` no GL, e o GL compara
   depth com `ndc.z*0.5+0.5`.
5. **Buffers por frame-in-flight**: qualquer dado de GPU escrito por frame no
   Vulkan precisa de `MAX_FRAMES_IN_FLIGHT` (=2) cópias (`StreamBuf`,
   ver `frame_ubos`/`instance_bufs`). Escrever após `begin_frame()` (fence).
6. **Instancing**: binding 1 de vértice = mat4 do modelo (64 B, locations
   5–8, divisor 1 no GL). Grupos formados por `GroupKey` — novo campo de
   material que afete o desenho PRECISA entrar no `GroupKey::new`.
7. **egui_glow suja o estado GL** — depois de pintar UI, restaurar
   (`SCISSOR_TEST`/`BLEND` off, `DEPTH_TEST`/`FRAMEBUFFER_SRGB` on). Já há
   código exemplo no draw GL.
8. **Descriptor pools**: novo binding/set no Vulkan exige revisar
   `pool_sizes` em `VulkanScene::new`.
9. Nomes de campo do Bevy 0.19 mudaram vs docs antigos (ex.:
   `shadow_maps_enabled`, não `shadows_enabled`). Compile cedo e deixe o
   rustc corrigir os paths.
10. Warnings de recurso não suportado: usar `renderer.warn_once(chave, msg)`
    ou o sistema `flo_diagnostics` (uma vez por categoria, nunca spam).

**Como capturar tela (Wayland/GNOME, janelas via XWayland):**
```bash
env -u WAYLAND_DISPLAY [VARS] ./target/debug/examples/<exemplo> &
sleep 8
WID=$(xwininfo -root -tree | grep '"<exemplo>"' | head -1 | awk '{print $1}')
import -window "$WID" saida.png
```

**Regressão obrigatória ao fim de CADA fase:**
```bash
cargo build --examples                       # 0 erros
# drop_in, drop_in_egui, grapes_1000, mannequin_animation
# em FLO_BACKEND=vulkan e opengl: sem panic, sem VALIDATION, imagem íntegra
# benchmark não pode regredir >10%:
cargo build --release --example grapes_1000
# BACKEND=flo FLO_BACKEND=vulkan → FPS médio ≥ 700 (referência: 779)
```

---

## Fase 0 — Harness de validação `parity_lab`

**Objetivo:** transformar "comparar com o Bevy" em script. Todas as fases
seguintes validam com ele.

**Tasks**
- T0.1 Criar `examples/parity_lab.rs` (+ entrada no Cargo.toml): cena
  controlada pela env `SCENE=<nome>`, com `BACKEND=bevy|flo` como no
  `drop_in`. Cenas iniciais: `basic` (cubo+plano+3 luzes+sombras),
  `alpha` (4 esferas, um alpha mode cada), `fog`. Câmera estática (sem
  animação!) para screenshots determinísticos. Cada fase adiciona cenas.
- T0.2 Criar `scripts/parity_check.sh <cena> [limiar]`: roda o parity_lab em
  `bevy`, `flo`+vulkan e `flo`+opengl; captura (workflow acima); recorta a
  área útil da janela (`convert -crop`, descartar barra de título ~90 px);
  compara com `compare -metric RMSE a.png b.png null:` normalizado.
  Saída: PASS/FAIL por par (flo-vk×bevy, flo-gl×bevy, flo-vk×flo-gl).
  Limiar default: 0.08 (8 % RMSE) — folga para PCF/AA; pares flo×flo: 0.03.
- T0.3 Documentar no próprio script como adicionar cena nova.

**Validação da fase**: `scripts/parity_check.sh basic`, `alpha` e `fog`
retornam PASS nos três pares. (Se falhar aqui, o harness está errado — as
cenas já têm paridade comprovada por screenshot manual.)

---

## Fase 1 — Texturas: formatos e compressão

**Objetivo:** subir para a GPU qualquer `Image` que o Bevy decodifica:
comprimidas (KTX2 → BC1/2/3/4/5/6H/7, ASTC) e não-comprimidas além de RGBA8
(R8, RG8, RGBA16F, RGBA32F, R16F etc.), com mips pré-existentes.

**Contexto:** hoje `image_to_texture()` (scene_render.rs) só aceita
RGBA8/BGRA8 e descarta o resto. `Texture::create` (vulkan/texture.rs) e
`upload_rgba_texture` (opengl/advanced.rs) assumem RGBA8 sem mips.

**Tasks**
- T1.1 Substituir `TextureData` no caminho da cena por um tipo mais rico
  (novo `GpuImage` em scene/texture_data.rs): formato lógico próprio
  (enum FloTexFormat), `Vec` de níveis de mip `(w, h, bytes)`, flag srgb,
  `SamplerDesc`. Extrair de `Image`: `texture_descriptor.format`,
  `mip_level_count`, e fatiar `data` por mip (tamanho de cada nível =
  função do formato; blocos 4×4 para BCn/ASTC-4x4).
- T1.2 Mapear formatos: wgpu `TextureFormat` → (Vulkan `vk::Format`, GL
  internal format). Mínimo: Rgba8Unorm(Srgb), Bgra8, R8, Rg8, Rgba16Float,
  Rgba32Float, R16Float, Bc1/2/3/4/5/6h/7 (+variantes sRGB), Astc4x4.
  Formato sem suporte no device → `warn_once` + fallback textura branca
  (nunca sumir silenciosamente: hoje some).
- T1.3 Vulkan: generalizar `Texture::create` para formato + N mips
  (um `vkCmdCopyBufferToImage` por mip; `max_lod` do sampler = n_mips).
  Checar suporte com `get_physical_device_format_properties`.
- T1.4 GL: `glCompressedTexImage2D` por mip para comprimidos;
  `glTexImage2D` com internal format certo para os demais; se
  `mip_level_count == 1`, manter comportamento atual; ASTC em desktop
  frequentemente indisponível → checar extensão, senão warn+fallback.
- T1.5 Amostras de teste: gerar em `assets/parity/` um KTX2 BC7 + um BC1 +
  um RGBA16F a partir de um PNG do repo (ferramenta livre; commitar os
  arquivos). Cena `textures` no parity_lab usando os três em cubos lado a
  lado.

**Validação**: `scripts/parity_check.sh textures` PASS; rodar também com
`RUST_LOG=warn` e confirmar zero warns de formato nas cenas do harness.

---

## Fase 2 — Assets mutáveis (sincronização CPU→GPU)

**Objetivo:** `Assets<Image>` e `Assets<Mesh>` modificados re-sobem;
removidos liberam GPU; caches não crescem para sempre.

**Contexto:** caches em `FloSceneRenderer::mesh_cache` e, por backend,
`tex_cache`, `set_cache`, `gpu_mesh_cache` — todos "sobe uma vez, nunca
mais olha".

**Tasks**
- T2.1 Na extração, adicionar `MessageReader<AssetEvent<Image>>` e
  `MessageReader<AssetEvent<Mesh>>` (0.19: eventos viraram *messages*; se
  `EventReader` compilar, usar). Coletar ids `Modified`/`Removed` do frame.
- T2.2 Encaminhar os ids ao renderer (novo método
  `invalidate(images: &[AssetId<Image>], meshes: &[AssetId<Mesh>])`):
  - `Modified` imagem → remover de `tex_cache` (upload re-acontece via
    `ensure_image`) e remover do `set_cache` toda entrada cujo key contenha
    o id (Vulkan).
  - `Modified` mesh → remover de `mesh_cache` + `gpu_mesh_cache`.
  - `Removed` → igual + destruir recursos GPU.
- T2.3 Vulkan: destruição segura — recursos ainda podem estar em uso por
  frame in flight. Implementar fila de lixo por slot: `Vec<(frame_idx,
  recurso)>` destruída após `wait_for_fences` do slot (em `begin_frame` já
  há a garantia; destruir no início do draw do MESMO slot 2 frames depois).
  Descriptor sets do `set_cache`: devolver com `free_descriptor_sets` exige
  pool com `FREE_DESCRIPTOR_SET`; alternativa aceitável: apenas remover do
  cache e deixar o set órfão no pool (documentar limite) — escolher a fila
  de lixo se der tempo, senão órfão + comentário `ponytail:`.
- T2.4 Cena `mutate` no parity_lab: textura procedural que muda de cor a
  cada 2 s (escrever em `Assets<Image>`) + mesh que troca vértices a cada
  2 s (`Assets<Mesh>`). Validação visual: cor/forma DEVEM mudar.

**Validação**: cena `mutate` — capturar em t=1s e t=3s; as duas capturas
DEVEM diferir (RMSE > 0.05 entre elas) e cada uma deve dar PASS vs
`BACKEND=bevy` no mesmo instante (tolerância de timing: capturar 0,5 s após
a troca). Rodar 60 s e conferir que a VRAM não cresce (olhar
`nvidia-smi --query-gpu=memory.used` estável ±5 %).

---

## Fase 3 — Tonemapping: TonyMcMapface e variantes

**Objetivo:** respeitar o componente `Tonemapping` da câmera. Default do
Bevy = `TonyMcMapface` (LUT 3D). Hoje flo força ACES fitted.

**Tasks**
- T3.1 Obter a LUT: o Bevy embute `tony_mc_mapface.ktx2` (CC0, de Tomasz
  Stachowiak) no crate `bevy_core_pipeline` (feature `tonemapping_luts`,
  já ativa). Copiar o arquivo do registry
  (`~/.cargo/registry/src/*/bevy_core_pipeline-*/src/tonemapping/luts/`)
  para `shaders/luts/`, commitá-lo e embuti-lo com `include_bytes!`.
  Decodificar no init com o crate `ktx2` (já na árvore via Bevy; adicionar
  como dep direta) + zstd → RGB9E5 ou F16 48×48×48.
- T3.2 Vulkan: imagem 3D + sampler linear clamp (binding novo no set 0 —
  binding 3; atualizar layout, pool e os writes dos frame sets e dos sets
  do shadow). GL: `TEXTURE_3D` na unit 7.
- T3.3 Shader (`tonemap.glsl`): `tonemap_display(color, mode)` com modes:
  0 None (clamp), 1 Reinhard, 2 ReinhardLuminance, 3 AcesFitted (atual),
  4 AgX (aproximação analítica publicada), 5 SomewhatBoringDisplayTransform,
  6 TonyMcMapface (LUT: `uv = color/(color+1)` mapeado ao cubo 48³ —
  copiar exatamente o mapeamento do WGSL do Bevy,
  `bevy_core_pipeline/src/tonemapping/tonemapping_shared.wgsl`),
  7 BlenderFilmic (se sobrar tempo; senão warn→TonyMcMapface).
  Modo vai no `FrameData` (novo vec4 `tonemap_params`, x = mode).
- T3.4 Extração: `Option<&Tonemapping>` da câmera (já existe query no
  `flo_diagnostics` — remover o warn de lá). Default quando ausente:
  TonyMcMapface (igual Bevy).
- T3.5 Atualizar exemplos: remover `Tonemapping::AcesFitted` do drop_in
  (deixar default) e o `align_bevy_tonemapping` do FloPlugin (não é mais
  necessário).

**Validação**: cena `basic` do parity_lab SEM tonemapping explícito
(default TonyMcMapface) → PASS vs bevy; cena `tonemap` com 3 câmeras
alternadas por env (`TONEMAP=aces|reinhard|tony|none`) → PASS em cada modo.
Atenção: este é o teste visual mais sensível do plano — se o RMSE ficar
entre 0.05–0.10, inspecionar a olho antes de aceitar.

---

## Fase 4 — Culling, RenderLayers e present_mode

**Tasks**
- T4.1 Frustum culling: na extração, montar os 6 planos do frustum a partir
  de `view_proj` (cuidado: reverse-Z infinito → sem plano far). Query de
  meshes ganha `Option<&Aabb>` (`bevy::camera::primitives::Aabb`; Bevy
  calcula automático) e `Option<&NoFrustumCulling>`. AABB transformado
  pelo `GlobalTransform` (teste esfera-envolvente basta: centro + raio =
  meia-diagonal × maior escala). Sem Aabb ou com NoFrustumCulling →
  desenha. Sombras: NÃO cullar casters pelo frustum da câmera (usar lista
  completa para os shadow passes — separar as listas na extração:
  `groups` ganha flag `in_camera_frustum`; main pass pula, shadow não).
- T4.2 `RenderLayers`: query da câmera e das entidades/luzes ganham
  `Option<&RenderLayers>` (path provável `bevy::camera::visibility::`).
  Regra do Bevy: ausente = layer 0; desenha se interseção não-vazia com a
  câmera. Aplicar a meshes E luzes.
- T4.3 `present_mode`: extração passa `window.present_mode` no
  `ExtractedFrame`. Vulkan: mapear
  `Immediate→IMMEDIATE, Mailbox/AutoNoVsync→MAILBOX (fallback IMMEDIATE→FIFO),
  Fifo/AutoVsync→FIFO`; mudou → `recreate_swapchain` com o modo novo
  (create_swapchain ganha parâmetro). GL: `set_swap_interval` 0/1 conforme.
- T4.4 Cena `layers` no parity_lab: 2 cubos em layers diferentes, câmera vê
  só layer 1; cena `culling`: 500 cubos espalhados, câmera olhando metade
  (validação de FPS, não de imagem).

**Validação**: `layers` PASS vs bevy (o cubo escondido não pode aparecer);
`culling`: FPS do flo com culling ≥ 1.3× o flo sem culling (medir com
`FLO_DISABLE_CULLING=1` como bypass de teste); `basic` continua PASS.
present_mode: rodar drop_in com `Window { present_mode: AutoVsync }` (via
env no exemplo) → FPS ≈ taxa do monitor (validar pelo fps_logger).

---

## Fase 5 — Sombras avançadas: point (cube), CSM, multi-luz

A maior fase. Fazer nesta ordem interna, commitando cada bloco.

**Tasks**
- T5.1 **Atlas de sombras de spot**: suportar até 4 spots com sombra
  (atlas 2×2 de 2048² ou array de 4 mapas — array é mais simples:
  `sampler2DShadow[4]` não pode ser indexado dinamicamente no GLSL 330;
  usar UM atlas 4096² com offset de viewport por luz e ajustar UV no frag:
  `uv*0.5 + offset(idx)`). `GpuLight.cone.z` = índice do slot (-1 sem
  sombra). `spot_light_space` vira `mat4[4]` no UBO.
- T5.2 **CSM direcional**: 2 cascatas (bounds do `CascadeShadowConfig`:
  `bounds[0]` e último; se só houver 1 bound, cascata única). Atlas 2×1 de
  (2×2048)×2048 ou dois viewports no mesmo mapa 4096×2048. No frag,
  escolher cascata por distância de view e ajustar UV/bias. Matrizes:
  `light_space` vira `mat4[2]` + vec4 com os splits.
- T5.3 **Point shadows (cube)**: para a 1ª point light com
  `shadow_maps_enabled`: depth cube 1024² (6 faces; 6 passes com
  perspective 90°, forward-Z). Armazenar DISTÂNCIA linear normalizada
  (dist/range) em R32F color attachment (mais simples e portátil que
  samplerCubeShadow com depth): frag do shadow pass da point escreve
  `length(worldPos - lightPos)/range` (novo mini-frag `shadow_point.frag`
  + variante GL). No frag da cena: `texture(samplerCube, dir).r + bias <
  dist/range` → sombra, com PCF simples de 4 taps jitterados.
  `GpuLight.cone.w` = 1 se essa point tem sombra.
- T5.4 Resoluções configuráveis: ler `DirectionalLightShadowMap` e
  `PointLightShadowMap` (resources) no init; usar `.size`.
- T5.5 Cenas `shadow_spot4` (4 spots), `shadow_csm` (plano 200×200,
  `maximum_distance` 150, objetos perto e longe), `shadow_point` (luz no
  centro de uma "sala" de 4 paredes + objetos).

**Validação**: as 3 cenas PASS vs bevy (limiar 0.10 nas de sombra — PCF
difere); `shadow_csm` inspecionar crop da região distante: a sombra não
pode "derreter" como hoje. Regressão completa (sombras tocam tudo).

---

## Fase 6 — Morph targets

**Objetivo:** blendshapes de glTF animando via `MorphWeights`.

**Contexto/pegadinha:** o Bevy guarda os deltas dos morph targets numa
TEXTURA (`mesh.morph_targets() -> Option<&Handle<Image>>`, formato
R32Float; layout: ver `bevy_mesh::morph`). Pesos em `MeshMorphWeights`
(componente na entidade do mesh; `MorphWeights` fica no pai).

**Tasks**
- T6.1 Na extração, entidade com `MeshMorphWeights` + mesh com morph
  targets → tratar como dinâmica (caminho CPU, igual skinning).
- T6.2 Decodificar a imagem de morph uma vez para
  `Vec<MorphTarget { pos_deltas, normal_deltas, tangent_deltas }>`
  (cache por AssetId<Mesh> em `FloSceneRenderer`), seguindo o layout de
  `bevy_mesh::morph::MorphTargetImage` (ler o fonte no registry).
- T6.3 Em `transform_mesh`, aplicar `v += Σ peso_i × delta_i` ANTES do
  skinning (ordem do glTF).
- T6.4 Cena `morph`: um glTF com blendshape animada (procurar em
  assets/ do repo; se não houver, gerar um .glb mínimo com 1 morph target
  — cubo→esfera — via script python/gltf ou commitar um pronto de fonte
  CC0) com pesos oscilando por seno do tempo… congelado num valor fixo
  para o screenshot (determinismo: setar peso 0.7 constante).

**Validação**: `morph` PASS vs bevy; conferir que peso 0 == mesh original
(rodar com `MORPH_W=0` e comparar com a cena sem morph: RMSE < 0.01).

---

## Fase 7 — StandardMaterial: varredura de campos restantes

**Tasks** (uma sub-branch de commits por item; validação individual)
- T7.1 `uv_transform` (Affine2): passar mat3 compactada em 2 vec4 no push
  constant (cols); aplicar no vert (`vUV = (M * vec3(uv,1)).xy`). Entra no
  `GroupKey`.
- T7.2 `emissive_exposure_weight`: peso w em `emissive` já ocupado pelo
  cutoff → mover cutoff para flags_mode.w? NÃO — flags_mode.w é
  receive_shadows. Solução: empacotar cutoff em `rmur` não dá (cheio).
  Adicionar um 5º vec4 ao push (80 B ainda < 128): `extra = [exposure_weight,
  cutoff, 0, 0]` e liberar `emissive.w`. Fórmula Bevy:
  `emissive.rgb *= mix(1.0, 1.0/exposure_factor?, weight)` — copiar de
  `bevy_pbr` (pbr_functions: `emissive.rgb * pow(2.0, ...)`, confirmar no
  fonte).
- T7.3 `alpha_to_coverage`: `AlphaMode::AlphaToCoverage` → pipeline com
  `alpha_to_coverage_enable(true)` (Vulkan, novo builder flag) /
  `glEnable(SAMPLE_ALPHA_TO_COVERAGE)` (GL). Grupo conta como OPACO
  (depth write on). Só efetivo com MSAA — sem MSAA trata como Mask(0.5).
- T7.4 Parallax (`depth_map`, `parallax_depth_scale`,
  `max_parallax_layer_count`, método Occlusion/Relief): 6ª textura no set
  de material (binding 5; GL unit 8 — units 5/6/7 ocupadas por sombras e
  LUT). Port do algoritmo de `bevy_pbr/src/render/parallax_mapping.wgsl`.
- T7.5 Clearcoat (fator, roughness; normal própria se sobrar tempo):
  segundo lobo especular GGX somado — port de `bevy_pbr` lighting.
  Fatores no vec4 `extra` (z=clearcoat, w=cc_roughness).
- T7.6 Anisotropy (strength/rotation): GGX anisotrópico no lobo principal
  (port Bevy). Exige tangentes (já temos).
- T7.7 Lightmaps: extrair `Mesh::ATTRIBUTE_UV_1` no `Vertex` (novo campo,
  stride muda → atualizar attrib pointers GL e vertex input Vulkan em TODOS
  os pipelines incl. sombra) + componente `Lightmap { image, uv_rect }` →
  7ª textura; soma `lightmap_color * exposure` ao indireto.
- T7.8 `ShadowFilteringMethod` da câmera: `Hardware2x2` (1 tap) e
  `Gaussian` (o atual 3×3); `Temporal` → warn → Gaussian.

**Validação**: cena nova por item no parity_lab (`uv_transform`, `parallax`,
`clearcoat`, `aniso`, `lightmap`, `a2c` — folhagem com MSAA). Cada uma PASS
vs bevy antes de seguir ao próximo item. `basic`/`alpha` sem regressão.

---

## Fase 8 — Skybox + EnvironmentMapLight (IBL)

**Tasks**
- T8.1 `Skybox` component (câmera): cubemap da `Image` (KTX2 cube — Fase 1
  já sobe formatos; adicionar `ImageViewType::CUBE` no Vulkan e
  `TEXTURE_CUBE_MAP` no GL para imagens com 6 layers). Desenho: fullscreen
  triangle no fim do pass opaco com depth test `GEQUAL` contra 0 (só onde
  não há geometria), direção = inverse(view_proj_sem_translação).
  `Skybox.brightness` multiplicando.
- T8.2 `EnvironmentMapLight { diffuse_map, specular_map, intensity }`:
  - Difuso: amostrar `diffuse_map` (irradiance cube pré-convoluída — os
    assets do Bevy já vêm assim) com N → substitui/soma ao ambient flat
    conforme Bevy (substitui; `AmbientLight` continua somando).
  - Especular: `specular_map` com mips = roughness (LOD =
    roughness × (n_mips-1)), Fresnel com aproximação analítica de
    Karis para o BRDF env (sem LUT 2D): copiar `EnvBRDFApprox` do fonte
    Bevy/Filament.
- T8.3 Bindings: 2 cubemaps por câmera → set 0 bindings 4/5 (Vulkan),
  units 9/10 (GL). Fallback: cubemap 1×1 preto.
- T8.4 Cena `ibl`: esferas metálicas roughness 0→1 + Skybox usando os
  assets de env do repo do Bevy (`pisa_*` KTX2, CC0 — commitar em
  assets/parity/).

**Validação**: `ibl` PASS vs bevy (limiar 0.10 — prefiltering difere um
pouco); esfera metálica polida DEVE refletir o céu (inspeção manual do
crop além do RMSE). `basic` sem regressão.

---

## Fase 9 — Multi-câmera, viewport e render-to-texture

**Objetivo:** N câmeras ativas ordenadas por `order`, `Camera::viewport`,
`RenderTarget::Image` e `ClearColorConfig::None` corretos.

**Tasks**
- T9.1 Refatorar extração: `ExtractedFrame` vira `Vec<ExtractedView>`
  (uma por câmera ativa, ordenada por `order`), cada uma com FrameData,
  clear config, viewport (`Camera.viewport`: origem+tamanho físicos),
  target (janela ou AssetId<Image>) e RenderLayers aplicados aos grupos
  (grupos são POR VIEW agora — cuidado com custo: reusar a lista completa
  e filtrar índices por view).
- T9.2 Vulkan: um render pass da cena POR view no mesmo command buffer.
  Views na janela: primeira dá LOAD_OP_CLEAR, seguintes LOAD (variantes de
  render pass "clear" e "load" — criar as duas no SceneTargets).
  `ClearColorConfig::None` → usar a variante LOAD também na primeira.
  Viewport/scissor dinâmicos já existem — usar o retângulo da view.
- T9.3 `RenderTarget::Image`: criar (e cachear por AssetId) uma imagem
  destino renderizável + depth próprio; após o pass, transicionar para
  SHADER_READ e registrar no `tex_cache` com o MESMO AssetId da Image alvo
  — assim materiais que usam essa Image amostram o resultado
  automaticamente. GL: FBO com textura colorida por alvo.
  (Espelho/portal = câmera 2 → Image → material do plano.)
- T9.4 Sombras: continuam globais (1× por frame, não por view).
- T9.5 egui: pintar só na última view da JANELA.
- T9.6 Cenas `two_cams` (principal + minimapa com viewport no canto,
  layers distintos) e `rtt` (câmera 2 → Image → aplicada num quad).

**Validação**: `two_cams` e `rtt` PASS vs bevy; conferir minimapa no canto
certo (crop) e o quad mostrando a outra câmera. Regressão completa + FPS
`basic` sem queda >5 % (1 view não pode pagar o custo de N).

---

## Fase 10 — Espinha HDR + pós-processamento núcleo

Pré-requisito das demais de pós. Fazer 10a antes de tudo.

**Tasks**
- T10a HDR intermediário: quando `Camera.hdr == true` OU um efeito de pós
  estiver presente, renderizar a cena em RGBA16F (novo attachment no
  SceneTargets) e mover o tonemap para um pass fullscreen próprio
  (cena passa a escrever linear HDR; tonemap+LUT viram o último pass antes
  do egui). Sem efeitos e hdr=false → caminho atual intacto (zero custo).
- T10b `Bloom`: threshold+downsample×N+upsample aditivo (13-tap do Bevy é
  ideal; gaussian 5-tap aceitável na 1ª versão), intensity/low_frequency
  do componente. Vulkan: cadeia de passes em imagens de mip; GL: FBOs.
- T10c `ColorGrading` (componente da câmera) + `DebandDither`: aplicar no
  pass de tonemap (matriz/curvas do Bevy; dither = triangular noise).
- T10d FXAA (componente `Fxaa`): pass fullscreen padrão (port do algoritmo
  3.11 — o Bevy usa esse). TAA/SMAA/SSAO/SSR/DoF/motion blur: warn_once e
  registrar como fase futura (fora deste plano).

**Validação**: cenas `bloom` (esfera emissiva forte) e `grading` PASS vs
bevy com limiar 0.10; `basic` byte-idêntico ao pré-fase (RMSE < 0.01) com
hdr=false e sem efeitos — prova de que o caminho rápido não mudou.

---

## Fase 11 — Extras de fechamento

- T11.1 Gizmos: extrair `bevy_gizmos` (storage `GizmoStorage`/linhas) e
  desenhar via pipeline de linhas existente. Cena `gizmos`.
- T11.2 Wireframe plugin (`Wireframe` component): pipeline `polygon_mode
  LINE` (Vulkan) / `glPolygonMode` (GL).
- T11.3 `AlphaMode::AlphaToCoverage` já em T7.3; `Msaa` mudando em runtime:
  recriar SceneTargets+pipelines quando o componente mudar (hoje warn).
- T11.4 Transmission/OIT/decals/volumetric: reavaliar demanda; manter
  warn_once. NÃO implementar sem decisão.
- T11.5 Atualizar PARITY.md (status ✅) e README (cobertura + benchmark
  novo) e rodar o benchmark final.

**Validação**: suite inteira do parity_check (todas as cenas) PASS numa
rodada só; benchmark ≥ 700 FPS vulkan no grapes_1000.

---

## Apêndice — fora do contrato (não implementar)

| Item | Motivo | Alternativa documentada |
|---|---|---|
| `bevy_ui`/2D/sprites/texto | Reimplementar o batching 2D inteiro; ROI baixo | egui (adapter pronto) |
| `Material` WGSL customizado | WGSL≠GLSL por definição | `FloSurface`; futura API GLSL própria se houver demanda |
| Multi-janela | 1 swapchain/contexto por janela; raro | — |
| Deferred/meshlets/GPU-driven | Experimental no próprio Bevy | — |

## Ordem e dependências

```
F0 → F1 → F2 → F3 → F4 → F5 → F6 → F7 → F8 → F9 → F10 → F11
      └────────── F1 é pré-requisito de F3 (ktx2) e F8 (cubemaps KTX2)
      F9 depende de F4 (RenderLayers); F10 depende de F3 (tonemap movível)
```

Commit por task ou bloco coeso; mensagem `feat:`/`fix:` como o histórico.
Ao fim de cada FASE: regressão obrigatória + `scripts/parity_check.sh` de
todas as cenas existentes + commit + atualização de status neste arquivo
(marcar tasks com [x]).
