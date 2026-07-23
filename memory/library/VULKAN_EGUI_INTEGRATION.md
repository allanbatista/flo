# Integração egui do renderer Vulkan

## Responsabilidade

Mantém o contexto egui e desenha sua saída no renderer Vulkan compartilhado.

## Entidades

- `EguiIntegration`: encapsula `egui_ash_renderer::Renderer` e seu contexto UI.
- `VulkanRendererUnified`: recebe a saída egui ao gravar o command buffer.
- `egui_legacy`: alias local de `egui` `0.32`, compatível com `egui-ash-renderer` `0.9`.

## Relações

- `EguiIntegration` cria texturas e primitives para `egui-ash-renderer`.
- `VulkanRendererUnified` usa os mesmos tipos de `egui_legacy` ao encaminhar essa saída.

## Fluxo

O contexto UI gera `FullOutput`; o renderer envia texturas, primitives e libera texturas com o mesmo conjunto de tipos legado.

## Fontes no codigo

- `src/egui_integration.rs`
- `src/vulkan_renderer_unified.rs`
- `Cargo.toml`
