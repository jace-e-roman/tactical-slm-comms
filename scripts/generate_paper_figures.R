#!/usr/bin/env Rscript
# Publication-quality R (ggplot2) vector PDF figures for tactical-slm-comms.
# Reads saved benchmark JSON files in results/ and writes vector PDFs to manuscript/figures/.

.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressPackageStartupMessages({
  library(ggplot2)
  library(jsonlite)
  library(scales)
})

# Resolve repo root relative to script path (works from repo root or scripts/)
script_arg <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
root <- if (length(script_arg) > 0) {
  normalizePath(file.path(dirname(sub("^--file=", "", script_arg)), ".."))
} else {
  normalizePath(".")
}

results_dir <- file.path(root, "results")
figs_dir    <- file.path(root, "manuscript", "figures")
dir.create(figs_dir, recursive = TRUE, showWarnings = FALSE)

eval_data <- fromJSON(file.path(results_dir, "paper_eval_n40.json"), simplifyVector = TRUE)
mlx_data  <- fromJSON(file.path(results_dir, "mlx_full_benchmark.json"), simplifyVector = TRUE)
real_data <- fromJSON(file.path(results_dir, "real_corpus_eval.json"), simplifyVector = TRUE)
lora_data <- fromJSON(file.path(results_dir, "lora_eval.json"), simplifyVector = TRUE)

# Shared academic journal theme
theme_paper <- function(base_size = 9.5) {
  theme_bw(base_size = base_size, base_family = "Helvetica") +
    theme(
      plot.title       = element_text(face = "bold", size = base_size + 1.2, hjust = 0.5, margin = margin(b = 6)),
      plot.subtitle    = element_text(size = base_size - 1, color = "#4b5563", hjust = 0.5, margin = margin(b = 6)),
      panel.grid.major = element_line(color = "#e5e7eb", linewidth = 0.35),
      panel.grid.minor = element_blank(),
      panel.border     = element_rect(color = "#374151", linewidth = 0.55),
      axis.title       = element_text(face = "bold", color = "#111827"),
      axis.text        = element_text(color = "#1f2937"),
      legend.position  = "bottom",
      legend.title     = element_blank(),
      legend.key.size  = unit(0.38, "cm"),
      legend.text      = element_text(size = base_size - 0.8),
      legend.margin    = margin(t = -2, b = 0),
      plot.margin      = margin(t = 6, r = 8, b = 4, l = 6)
    )
}

save_pdf <- function(p, name, w = 5.4, h = 3.1) {
  out <- file.path(figs_dir, paste0(name, ".pdf"))
  ggsave(out, plot = p, device = pdf, width = w, height = h, version = "1.4")
  cat("Wrote", basename(out), "\n")
}

# ---------------------------------------------------------------------------
# Figure 1: Structured Field Accuracy — Regex vs. qwen3:1.7b (95% Bootstrap CI)
# ---------------------------------------------------------------------------
reg <- eval_data$codecs[["regex-baseline"]]
slm <- eval_data$codecs[["slm:qwen3:1.7b"]]

df_acc <- data.frame(
  Regime = factor(
    rep(c("Clean (N=20)", "Messy / ASR (N=20)", "Overall (N=40)"), each = 2),
    levels = c("Clean (N=20)", "Messy / ASR (N=20)", "Overall (N=40)")
  ),
  Codec = factor(
    rep(c("regex-baseline (0.04 ms)", "slm:qwen3:1.7b (1.08 s)"), times = 3),
    levels = c("regex-baseline (0.04 ms)", "slm:qwen3:1.7b (1.08 s)")
  ),
  Mean = c(
    reg$clean$avg_field_acc,   slm$clean$avg_field_acc,
    reg$messy$avg_field_acc,   slm$messy$avg_field_acc,
    reg$overall$avg_field_acc, slm$overall$avg_field_acc
  ),
  CI_Low = c(
    reg$clean$field_acc_ci95[1],   slm$clean$field_acc_ci95[1],
    reg$messy$field_acc_ci95[1],   slm$messy$field_acc_ci95[1],
    reg$overall$field_acc_ci95[1], slm$overall$field_acc_ci95[1]
  ),
  CI_High = c(
    reg$clean$field_acc_ci95[2],   slm$clean$field_acc_ci95[2],
    reg$messy$field_acc_ci95[2],   slm$messy$field_acc_ci95[2],
    reg$overall$field_acc_ci95[2], slm$overall$field_acc_ci95[2]
  )
)

p1 <- ggplot(df_acc, aes(x = Regime, y = Mean, fill = Codec)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, color = "#1f2937", linewidth = 0.25) +
  geom_errorbar(
    aes(ymin = CI_Low, ymax = CI_High),
    position = position_dodge(width = 0.72),
    width = 0.18, linewidth = 0.45, color = "#111827"
  ) +
  geom_text(
    aes(y = CI_High + 0.035, label = sprintf("%.2f", Mean)),
    position = position_dodge(width = 0.72),
    size = 2.9, fontface = "bold", color = "#111827"
  ) +
  scale_fill_manual(values = c("regex-baseline (0.04 ms)" = "#94a3b8", "slm:qwen3:1.7b (1.08 s)" = "#d55e00")) +
  scale_y_continuous(limits = c(0, 1.13), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  labs(
    title = "Structured Field Accuracy: Rule-Based Regex vs. qwen3:1.7b",
    subtitle = "Error bars show 95% bootstrap confidence intervals (1,000 resamples)",
    x = NULL, y = "Mean Exact Field Accuracy"
  ) +
  theme_paper() +
  theme(panel.grid.major.x = element_blank())

save_pdf(p1, "fig_regex_vs_slm", w = 5.4, h = 3.15)

# ---------------------------------------------------------------------------
# Figure 2: Compression Ratio Across All Paradigms
# ---------------------------------------------------------------------------
df_ratio <- data.frame(
  Label = c(
    "lzma (N=40)",
    "raw-utf8 (N=40)",
    "zlib-9 (N=40)",
    "regex-baseline (N=40)",
    "qwen3:1.7b (N=40)",
    "qwen3:1.7b clean (N=20)",
    "mlx Llama-3.2-3B sem. (N=20)",
    "mlx-arith lossless (N=8)"
  ),
  Ratio = c(
    eval_data$codecs[["lzma"]]$overall$avg_compression_ratio,
    1.00,
    eval_data$codecs[["zlib-9"]]$overall$avg_compression_ratio,
    eval_data$codecs[["regex-baseline"]]$overall$avg_compression_ratio,
    eval_data$codecs[["slm:qwen3:1.7b"]]$overall$avg_compression_ratio,
    eval_data$codecs[["slm:qwen3:1.7b"]]$clean$avg_compression_ratio,
    mlx_data$mlx_semantic_20$avg_compression_ratio,
    mlx_data$mlx_arithmetic_lossless_8$avg_compression_ratio
  ),
  Group = c("Classical", "Classical", "Classical", "Rule-Based", "Semantic SLM", "Semantic SLM", "Semantic SLM", "Lossless LLM Arith.")
)
df_ratio$Label <- factor(df_ratio$Label, levels = df_ratio$Label)

p2 <- ggplot(df_ratio, aes(x = Ratio, y = Label, fill = Group)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#374151", linewidth = 0.5) +
  geom_col(width = 0.66, color = "#1f2937", linewidth = 0.25) +
  geom_label(
    aes(x = Ratio + 0.08, label = sprintf("%.2fx", Ratio)),
    hjust = 0, size = 2.75, fontface = "bold",
    fill = "white", linewidth = 0, label.padding = unit(0.08, "lines"), color = "#111827"
  ) +
  scale_fill_manual(values = c(
    "Classical"           = "#94a3b8",
    "Rule-Based"          = "#56b4e9",
    "Semantic SLM"        = "#d55e00",
    "Lossless LLM Arith." = "#009e73"
  )) +
  scale_x_continuous(limits = c(0, 5.45), breaks = 0:5, labels = function(x) paste0(x, "x"), expand = c(0, 0)) +
  labs(
    title = "Compression Ratio Across Paradigms",
    subtitle = "Dashed line marks 1.0x (uncompressed raw UTF-8); higher is better",
    x = "Compression Ratio (raw bytes / wire bytes)", y = NULL
  ) +
  theme_paper() +
  theme(panel.grid.major.y = element_blank()) +
  guides(fill = guide_legend(nrow = 2))

save_pdf(p2, "fig_compression_ratio", w = 5.4, h = 3.35)

# ---------------------------------------------------------------------------
# Figure 3: 1200 bps RF Air-Time — Clean vs. Contested (N=40)
# ---------------------------------------------------------------------------
idx1200 <- which(eval_data$crossover$baud_rates == 1200)
codecs_k <- c("lzma", "raw-utf8", "zlib-9", "slm:qwen3:1.7b")
codecs_l <- c("lzma", "raw-utf8", "zlib-9", "qwen3:1.7b")

df_air <- data.frame(
  Codec = factor(rep(codecs_l, each = 2), levels = codecs_l),
  Link  = factor(
    rep(c("Clean link (0% loss)", "20% loss + BER 0.002 + Hamming FEC"), times = length(codecs_k)),
    levels = c("Clean link (0% loss)", "20% loss + BER 0.002 + Hamming FEC")
  ),
  AirTime = as.numeric(unlist(lapply(codecs_k, function(k) {
    c(
      eval_data$crossover$clean[[k]]$air_time_ms[idx1200],
      eval_data$crossover$contested[[k]]$air_time_ms[idx1200]
    )
  })))
)

p3 <- ggplot(df_air, aes(x = Codec, y = AirTime, fill = Link)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.64, color = "#1f2937", linewidth = 0.25) +
  geom_text(
    aes(label = sprintf("%.0f", AirTime)),
    position = position_dodge(width = 0.72),
    vjust = -0.45, size = 2.7, fontface = "bold", color = "#111827"
  ) +
  scale_fill_manual(values = c(
    "Clean link (0% loss)"               = "#56b4e9",
    "20% loss + BER 0.002 + Hamming FEC" = "#0072b2"
  )) +
  scale_y_continuous(limits = c(0, 4650), labels = comma, expand = c(0, 0)) +
  labs(
    title = "RF Air-Time at 1200 bps: Clean vs. Contested (N=40)",
    subtitle = "64 B MTU (+4 B header), ARQ selective retransmission; lower is better",
    x = NULL, y = "Mean RF Air-Time (ms)"
  ) +
  theme_paper() +
  theme(panel.grid.major.x = element_blank())

save_pdf(p3, "fig_airtime_contested", w = 5.4, h = 3.1)

# ---------------------------------------------------------------------------
# Figure 4: Compute-vs-Bandwidth Crossover (Contested Link, Log Baud Axis)
# ---------------------------------------------------------------------------
bauds <- eval_data$crossover$baud_rates
df_cross <- data.frame(
  Baud = rep(bauds, times = 3),
  Codec = factor(
    rep(c("raw-utf8", "zlib-9", "qwen3:1.7b E2E (enc + air)"), each = length(bauds)),
    levels = c("raw-utf8", "zlib-9", "qwen3:1.7b E2E (enc + air)")
  ),
  E2E = c(
    eval_data$crossover$contested[["raw-utf8"]]$total_e2e_ms,
    eval_data$crossover$contested[["zlib-9"]]$total_e2e_ms,
    eval_data$crossover$contested[["slm:qwen3:1.7b"]]$total_e2e_ms
  )
)

p4 <- ggplot(df_cross, aes(x = Baud, y = E2E, color = Codec, linetype = Codec, shape = Codec)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.2) +
  scale_color_manual(values = c(
    "raw-utf8"                   = "#64748b",
    "zlib-9"                     = "#0072b2",
    "qwen3:1.7b E2E (enc + air)" = "#d55e00"
  )) +
  scale_linetype_manual(values = c(
    "raw-utf8"                   = "dashed",
    "zlib-9"                     = "dotted",
    "qwen3:1.7b E2E (enc + air)" = "solid"
  )) +
  scale_shape_manual(values = c(
    "raw-utf8"                   = 15,
    "zlib-9"                     = 17,
    "qwen3:1.7b E2E (enc + air)" = 16
  )) +
  scale_x_log10(breaks = bauds, labels = function(x) paste0(x, " bps")) +
  scale_y_continuous(limits = c(0, 14000), labels = comma, expand = expansion(mult = c(0, 0.03))) +
  labs(
    title = "Compute-vs-Bandwidth Crossover (Contested Link, N=40)",
    subtitle = "Total wall-clock latency (encode + ARQ/FEC air-time) vs. link baud rate",
    x = "Tactical Link Rate (log scale)", y = "Total End-to-End Latency (ms)"
  ) +
  theme_paper()

save_pdf(p4, "fig_crossover_latency", w = 5.4, h = 3.15)

# ---------------------------------------------------------------------------
# Figure 5: LoRA Adaptation on Held-Out Messy/ASR Split (TX-21..TX-40)
# ---------------------------------------------------------------------------
df_lora <- data.frame(
  Model = factor(
    c("regex-baseline\n(0.04 ms)", "qwen3:1.7b\n(zero-shot)", "Llama-3.2-3B\n(base)", "Llama-3.2-3B\n(+LoRA, 0.11%)"),
    levels = c("regex-baseline\n(0.04 ms)", "qwen3:1.7b\n(zero-shot)", "Llama-3.2-3B\n(base)", "Llama-3.2-3B\n(+LoRA, 0.11%)")
  ),
  Mean = c(
    reg$messy$avg_field_acc,
    slm$messy$avg_field_acc,
    lora_data$base$avg_field_acc,
    lora_data$lora$avg_field_acc
  ),
  CI_Low = c(
    reg$messy$field_acc_ci95[1],
    slm$messy$field_acc_ci95[1],
    lora_data$base$field_acc_ci95[1],
    lora_data$lora$field_acc_ci95[1]
  ),
  CI_High = c(
    reg$messy$field_acc_ci95[2],
    slm$messy$field_acc_ci95[2],
    lora_data$base$field_acc_ci95[2],
    lora_data$lora$field_acc_ci95[2]
  ),
  Fill = c("Rule", "Zero-shot", "Zero-shot", "LoRA")
)

p5 <- ggplot(df_lora, aes(x = Model, y = Mean, fill = Fill)) +
  geom_col(width = 0.62, color = "#1f2937", linewidth = 0.25) +
  geom_errorbar(aes(ymin = CI_Low, ymax = CI_High), width = 0.18, linewidth = 0.45, color = "#111827") +
  geom_text(aes(y = CI_High + 0.035, label = sprintf("%.2f", Mean)), size = 3.0, fontface = "bold", color = "#111827") +
  scale_fill_manual(values = c("Rule" = "#94a3b8", "Zero-shot" = "#56b4e9", "LoRA" = "#009e73")) +
  scale_y_continuous(limits = c(0, 1.08), breaks = seq(0, 1, 0.25), expand = c(0, 0)) +
  labs(
    title = "Held-Out Messy/ASR Field Accuracy (TX-21..TX-40, N=20)",
    subtitle = "LoRA (rank 8, 80 iters, 2m5s offline on Apple M5) jumps +15.0 pts over base",
    x = NULL, y = "Mean Exact Field Accuracy"
  ) +
  theme_paper() +
  theme(legend.position = "none", panel.grid.major.x = element_blank())

save_pdf(p5, "fig_lora_heldout", w = 5.4, h = 3.0)

# ---------------------------------------------------------------------------
# Figure 6: Real Corpus (ATCO2 + CrisisBench) Compression & GE+FEC Air-Time
# ---------------------------------------------------------------------------
r500 <- real_data$full_500
df_real <- data.frame(
  Codec = factor(
    c("lzma\n(N=500)", "raw-utf8\n(N=500)", "zlib-9\n(N=500)", "regex\n(N=500)", "qwen3:1.7b\n(N=40)", "mlx-arith\nlossless (N=40)"),
    levels = c("lzma\n(N=500)", "raw-utf8\n(N=500)", "zlib-9\n(N=500)", "regex\n(N=500)", "qwen3:1.7b\n(N=40)", "mlx-arith\nlossless (N=40)")
  ),
  Ratio = c(
    r500[["lzma"]]$overall$avg_ratio,
    1.00,
    r500[["zlib-9"]]$overall$avg_ratio,
    r500[["regex-baseline"]]$overall$avg_ratio,
    real_data$subset_40_slm_qwen3_1_7b$overall$avg_ratio,
    real_data$subset_40_mlx_arith$overall$avg_ratio
  ),
  CI_Low = c(
    r500[["lzma"]]$overall$ratio_ci95[1],
    1.00,
    r500[["zlib-9"]]$overall$ratio_ci95[1],
    r500[["regex-baseline"]]$overall$ratio_ci95[1],
    real_data$subset_40_slm_qwen3_1_7b$overall$ratio_ci95[1],
    real_data$subset_40_mlx_arith$overall$ratio_ci95[1]
  ),
  CI_High = c(
    r500[["lzma"]]$overall$ratio_ci95[2],
    1.00,
    r500[["zlib-9"]]$overall$ratio_ci95[2],
    r500[["regex-baseline"]]$overall$ratio_ci95[2],
    real_data$subset_40_slm_qwen3_1_7b$overall$ratio_ci95[2],
    real_data$subset_40_mlx_arith$overall$ratio_ci95[2]
  ),
  Group = c("Classical", "Classical", "Classical", "Rule-Based", "Semantic SLM", "Lossless LLM Arith.")
)

p6 <- ggplot(df_real, aes(x = Codec, y = Ratio, fill = Group)) +
  geom_hline(yintercept = 1.0, linetype = "dashed", color = "#374151", linewidth = 0.45) +
  geom_col(width = 0.64, color = "#1f2937", linewidth = 0.25) +
  geom_errorbar(aes(ymin = CI_Low, ymax = CI_High), width = 0.16, linewidth = 0.4, color = "#111827") +
  geom_label(
    aes(y = CI_High + 0.22, label = sprintf("%.2fx", Ratio)),
    size = 2.8, fontface = "bold", fill = "white", linewidth = 0,
    label.padding = unit(0.08, "lines"), color = "#111827"
  ) +
  scale_fill_manual(values = c(
    "Classical"           = "#94a3b8",
    "Rule-Based"          = "#56b4e9",
    "Semantic SLM"        = "#d55e00",
    "Lossless LLM Arith." = "#009e73"
  )) +
  scale_y_continuous(limits = c(0, 5.4), breaks = 0:5, labels = function(x) paste0(x, "x"), expand = c(0, 0)) +
  labs(
    title = "Real Open-Source Corpus: ATCO2 VHF Radio + CrisisBench",
    subtitle = "95% bootstrap CIs; mlx-arith achieves 100% exact round-trip (40/40) at 1.94 BPC",
    x = NULL, y = "Compression Ratio (raw / wire)"
  ) +
  theme_paper() +
  theme(panel.grid.major.x = element_blank()) +
  guides(fill = guide_legend(nrow = 2))

save_pdf(p6, "fig_real_corpus", w = 5.4, h = 3.25)
