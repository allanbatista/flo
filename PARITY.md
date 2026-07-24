# Mapa de paridade flo × Bevy 0.19

Status honesto do que falta para o flo substituir o renderer nativo em
qualquer projeto Bevy. Atualizado em 2026-07-23, após a rodada 2.

Legenda: **Impacto** = o que quebra/difere num app típico ·
**Esforço** S (<½ dia) / M (1–2 dias) / L (vários dias) ·
✅ coberto · ⚠️ parcial · ❌ ausente

## Progresso da rodada 3 (paridade total) — 2026-07-24

Concluído e validado pelo harness RMSE (`scripts/parity_check.sh`):
✅ F1 formatos/compressão de textura (BCn/ASTC, não-RGBA8, mips) ·
✅ F2 assets mutáveis (re-upload/liberação) ·
✅ F3 tonemapping (TonyMcMapface default + 8 modos, LUT 3D) ·
✅ F4 frustum culling + RenderLayers + present_mode ·
✅ F5 sombras avançadas — CSM direcional (2 cascatas) + spot + **point-light
cube shadows** (atlas de 6 faces) ·
✅ F6 morph targets (blendshapes) ·
✅ F7 (parcial) uv_transform + emissive_exposure_weight (corrige bug do emissivo).

Resta: F7 campos niche do StandardMaterial (parallax, clearcoat, anisotropy,
lightmaps, transmission, alpha_to_coverage, ShadowFilteringMethod),
F8 skybox/IBL, F9 multi-câmera/RTT, F10 HDR+pós-fx, F11 fechamento.

## O que já está coberto

Pipeline forward do `StandardMaterial`: base color / metallic-roughness /
normal / occlusion / emissive (fator + textura), todos os `AlphaMode` com os
blend states exatos do Bevy, unlit, `cull_mode`/`double_sided`, cores de
vértice, samplers por imagem; luzes dir/point/spot (≤16) com falloff
Filament; sombras direcional + spot (PCF 2048²); `DistanceFog` completo;
`AmbientLight` global e por câmera; `Exposure`; reverse-Z; MSAA 4×; resize;
visibility; `ClearColor`; câmera ativa por `order`; skinning CPU; instancing
automático; egui via bevy_egui; shaders embutidos; diagnóstico warn-once.

---

## Tier 1 — Quebra ou altera apps comuns silenciosamente

| Item | Status | Impacto | Esforço |
|---|---|---|---|
| **Texturas comprimidas (KTX2/Basis: BC1-7, ASTC) e formatos != RGBA8** (R8, RG8, RGBA16F, HDR/EXR) | ❌ (warn + textura some) | Qualquer projeto que otimizou texturas; `zstd`/`ktx2` estão nas features default do Bevy | M — mapear formatos wgpu→Vulkan/GL, upload comprimido direto, mips pré-gerados do KTX2 |
| **Assets mutáveis**: `Assets<Image>`/`Assets<Mesh>` modificados após o 1º upload nunca são re-enviados; assets removidos vazam GPU | ❌ | Apps com texturas geradas em runtime (vídeo, atlas dinâmico, terrain streaming) mostram conteúdo velho para sempre | M — ouvir `AssetEvent::{Modified,Removed}` e invalidar caches |
| **Tonemapping `TonyMcMapface`** (default do Bevy!) e demais (`Reinhard`, `AgX`, `SomewhatBoringDisplayTransform`, `None`) | ⚠️ (sempre ACES fitted + warn) | Todo app que NÃO setou tonemapping explícito vê cores diferentes do Bevy nativo | M — embutir a LUT 3D do TonyMcMapface (CC0) + variantes analíticas |
| **Sombras point light** (cube map, 6 faces) | ❌ (warn) | Qualquer cena indoor com `PointLight { shadow_maps_enabled: true }` | L — cube depth map + sampling por face nos dois backends |
| **CSM (cascatas) na direcional** | ⚠️ (mapa único com fit no frustum) | Cenas abertas com `maximum_distance` grande: sombra amaciada/serrilhada longe | M — 2–4 cascatas + seleção por profundidade no frag |
| **Múltiplas luzes com sombra do mesmo tipo** | ⚠️ (1 dir + 1 spot) | Cenas com vários spots sombreados (comum em interiores) | M — atlas de shadow maps + índice por luz |
| **Frustum culling** (+ respeitar `Aabb`/`NoFrustumCulling`) | ❌ (desenha tudo) | Perf em cenas grandes; Bevy culla por padrão | S/M — teste AABB×frustum na extração |
| **`RenderLayers`** (câmera ↔ entidade ↔ luz) | ❌ (ignora, desenha tudo) | Apps que escondem layers (minimapa, primeira pessoa) mostram tudo | S — filtro na extração |
| **`Window.present_mode`** | ❌ (Vulkan força MAILBOX, GL força no-vsync) | App que pede `AutoVsync`/`Fifo` roda destravado (bateria/tearing) | S — mapear PresentMode→swapchain/swap interval, recriar quando mudar |
| **Morph targets** (`MorphWeights`, blendshapes de glTF) | ❌ (mesh renderiza sem morph) | Animação facial/corporal de glTF; par do skinning | M — aplicar pesos no caminho CPU dinâmico |
| **`Camera::hdr`** | ❌ (sempre sRGB8) | Sem efeito visual direto hoje, mas pré-requisito de bloom | (junto com pós-fx) |

## Tier 2 — Campos restantes do StandardMaterial

| Item | Status | Impacto | Esforço |
|---|---|---|---|
| `uv_transform` (offset/scale/rotação de UV) | ❌ | Comum (tiling de texturas) | S — mat3 no push constant |
| `emissive_exposure_weight` | ❌ (assumido 0) | Emissivos ficam mais/menos intensos que no Bevy | S |
| Parallax mapping (`depth_map`, `parallax_depth_scale`, …) | ❌ | Nicho | M |
| Clearcoat (fator, roughness, normal) | ❌ | Materiais de carro/verniz | M — lobo especular extra |
| Transmission (specular/diffuse, `ior`, `thickness`, atenuação) | ❌ | Vidro/líquidos realistas | L — exige passes extras |
| Anisotropy (strength/rotation/texture) | ❌ | Metal escovado/cabelo | M |
| Lightmaps (`Lightmap` component, UV1) | ❌ (UV1 nem é extraído) | GI baked | M |
| `alpha_to_coverage` real (A2C com MSAA) | ⚠️ (vira Blend) | Folhagem densa | S — flag no pipeline |
| `ShadowFilteringMethod` (Gaussian/Temporal) | ⚠️ (PCF 3×3 fixo) | Qualidade de sombra | S/M |
| `DirectionalLightShadowMap`/`PointLightShadowMap` (resolução configurável) | ⚠️ (2048 fixo) | Qualidade/perf | S |

## Tier 3 — Ambiente e pós-processamento

| Item | Status | Impacto | Esforço |
|---|---|---|---|
| `Skybox` component | ❌ (fundo = ClearColor) | Visual imediato em qualquer cena outdoor | M — cubemap + pass de fundo |
| `EnvironmentMapLight` (IBL difuso+especular) | ❌ (só ambient flat) | Materiais metálicos ficam sem reflexo — diferença visual grande em PBR | L — prefiltering ou LUTs pré-computadas |
| Bloom | ❌ | Muito usado; precisa de HDR target | L |
| SSAO | ❌ | Qualidade AO de contato | L |
| TAA / FXAA / SMAA | ⚠️ (MSAA cobre o caso default) | Apps que escolhem AA pós | M/L |
| `ColorGrading` / `DebandDither` | ❌ | Ajuste fino de imagem | M |
| `VolumetricFog`/`FogVolume` (god rays) | ❌ (`DistanceFog` ok) | Nicho | L |
| OIT (transparência independente de ordem) | ❌ (sort por entidade) | Transparências que se cruzam | L |
| Decals (`ClusteredDecal`) | ❌ | Nicho | L |
| Wireframe plugin / Gizmos | ❌ (Gizmos não desenham) | Debug visual | M — gizmos têm extração própria |

## Tier 4 — Estrutural (fora do contrato atual — decidir se entram)

| Item | Status | Nota |
|---|---|---|
| Múltiplas câmeras / viewports / split-screen | ❌ (menor `order` vence, warn) | Exige N passes por frame — refactor médio do draw loop |
| **Render-to-texture** (`RenderTarget::Image`) | ❌ | Portais, espelhos, thumbnails; depende de multi-câmera |
| Múltiplas janelas | ❌ | Um swapchain/contexto por janela |
| `bevy_ui` / 2D / sprites / texto | ❌ (warn; egui é a alternativa) | Reimplementar o batching 2D inteiro — provavelmente nunca |
| `Material` trait customizado (WGSL) | ❌ (FloSurface como válvula) | Impossível por definição (WGSL≠GLSL); alternativa: API de material GLSL própria |
| Deferred rendering / meshlets / GPU-driven | ❌ | Bevy experimental; não faz sentido no flo |
| GPU skinning / morph na GPU | ⚠️ (CPU funciona) | Só perf com muitos personagens |

---

## Ordem recomendada (rodada 3)

Critério: primeiro o que **silenciosamente quebra** um app existente, depois o
que **muda o visual default**, depois qualidade.

1. **Texturas KTX2/comprimidas + formatos extras** — hoje a textura simplesmente some.
2. **Assets mutáveis (Modified/Removed)** — correção de dados velhos + vazamento.
3. **Tonemapping TonyMcMapface + variantes** — o default do Bevy; sem isso todo
   drop-in muda as cores do jogo.
4. **Frustum culling + RenderLayers + present_mode** — três itens S que fecham
   comportamento básico.
5. **Sombras: point (cube), CSM, multi-luz** — última grande lacuna de luz.
6. **uv_transform + emissive_exposure_weight + A2C + resoluções de sombra** — varredura S do Tier 2.
7. **Skybox + EnvironmentMapLight** — maior salto visual restante para PBR.

Depois disso, Tier 3 (pós-fx) e Tier 4 são decisões de produto, não lacunas:
cada um muda o contrato do flo (HDR intermediário, multi-pass, API própria).
