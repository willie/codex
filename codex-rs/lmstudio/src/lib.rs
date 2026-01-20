mod client;

pub use client::LMStudioClient;
pub use client::LMStudioModelInfo;
use codex_core::config::Config;

/// Default OSS model to use when `--oss` is passed without an explicit `-m`.
pub const DEFAULT_OSS_MODEL: &str = "openai/gpt-oss-20b";

/// Result from ensuring OSS provider is ready, including any discovered model info.
#[derive(Debug, Clone, Default)]
pub struct OssReadyResult {
    /// The discovered context window size, if available from the provider's API.
    pub discovered_context_window: Option<i64>,
}

/// Prepare the local OSS environment when `--oss` is selected.
///
/// - Ensures a local LM Studio server is reachable.
/// - Checks if the model exists locally and downloads it if missing.
/// - Returns discovered model info including context window if available.
pub async fn ensure_oss_ready(config: &Config) -> std::io::Result<OssReadyResult> {
    let model = match config.model.as_ref() {
        Some(model) => model,
        None => DEFAULT_OSS_MODEL,
    };

    // Verify local LM Studio is reachable.
    let lmstudio_client = LMStudioClient::try_from_provider(config).await?;

    // Try to get models with context length info
    let discovered_context_window = if config.model_context_window.is_none() {
        match lmstudio_client.fetch_models_with_info().await {
            Ok(models) => {
                // Check if the model exists, download if not
                if !models.iter().any(|m| m.id == model) {
                    lmstudio_client.download_model(model).await?;
                    // Re-fetch after download to get context length
                    match lmstudio_client.fetch_models_with_info().await {
                        Ok(updated_models) => updated_models
                            .iter()
                            .find(|m| m.id == model)
                            .and_then(|m| m.max_context_length),
                        Err(_) => None,
                    }
                } else {
                    // Find context window for our model
                    let ctx = models
                        .iter()
                        .find(|m| m.id == model)
                        .and_then(|m| m.max_context_length);
                    if let Some(ctx_val) = ctx {
                        tracing::info!(
                            "Discovered context window for model {}: {} tokens",
                            model,
                            ctx_val
                        );
                    }
                    ctx
                }
            }
            Err(err) => {
                // Fall back to simple fetch_models
                tracing::debug!(
                    "Failed to fetch models with info from LM Studio: {}. Falling back.",
                    err
                );
                match lmstudio_client.fetch_models().await {
                    Ok(models) => {
                        if !models.iter().any(|m| m == model) {
                            lmstudio_client.download_model(model).await?;
                        }
                    }
                    Err(err) => {
                        tracing::warn!("Failed to query local models from LM Studio: {}.", err);
                    }
                }
                None
            }
        }
    } else {
        // User already configured context window, just ensure model exists
        match lmstudio_client.fetch_models().await {
            Ok(models) => {
                if !models.iter().any(|m| m == model) {
                    lmstudio_client.download_model(model).await?;
                }
            }
            Err(err) => {
                tracing::warn!("Failed to query local models from LM Studio: {}.", err);
            }
        }
        None
    };

    // Load the model in the background
    tokio::spawn({
        let client = lmstudio_client.clone();
        let model = model.to_string();
        async move {
            if let Err(e) = client.load_model(&model).await {
                tracing::warn!("Failed to load model {}: {}", model, e);
            }
        }
    });

    Ok(OssReadyResult {
        discovered_context_window,
    })
}
