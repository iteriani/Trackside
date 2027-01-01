//! Trackside-styled ImGui panel for Uma Ladder (Independent Training -> training.umaladder.moe).
//! Lives inside `Insert -> Plugins -> Uma Ladder (IT)`.

use std::sync::{Mutex, OnceLock};

use hudhook::imgui::{ClipboardBackend, Ui};

use crate::overlay::{
    btn, btn_primary, help_icon, open_url, opt_semibold, status_dot, text_wrapped_colored,
    toggle_row, BAD, BLUE, DIM, GOLD, GOOD, TEXT, WARN,
};
use crate::umaladder::{
    captures_dir, get_config, get_ui_snapshot, request_extract, retry_upload, update_config,
    StatusKind, DEFAULT_API_URL, TOKENS_PAGE_URL,
};

#[derive(Default)]
struct MenuUiState {
    token_buf: String,
    url_buf: String,
    initialized: bool,
    show_advanced: bool,
}

fn ui_state() -> &'static Mutex<MenuUiState> {
    static ST: OnceLock<Mutex<MenuUiState>> = OnceLock::new();
    ST.get_or_init(|| Mutex::new(MenuUiState::default()))
}

fn kind_color(kind: StatusKind) -> [f32; 4] {
    match kind {
        StatusKind::Ok => GOOD,
        StatusKind::Duplicate => BLUE,
        StatusKind::Busy | StatusKind::Warn => WARN,
        StatusKind::Error => BAD,
        StatusKind::Idle => DIM,
    }
}

pub(crate) fn draw_menu_panel(ui: &Ui, w: f32) {
    let cfg = get_config();
    let snap = get_ui_snapshot();

    ui.dummy([0.0, 4.0]);
    status_dot(ui, kind_color(snap.status_kind), &snap.status_text);
    ui.same_line();
    help_icon(
        ui,
        "Native Independent Training (IT) capture & auto-upload for training.umaladder.moe \
         (no Hachimi or external extractor required). Captures are always saved locally to \
         trackside-umaladder\\ first, then uploaded with your Bearer token from \
         training.umaladder.moe/settings/tokens.",
    );
    ui.dummy([0.0, 6.0]);

    if toggle_row(ui, "##ul_en", "Enable Uma Ladder", cfg.enabled, w) {
        let nxt = !cfg.enabled;
        update_config(|c| c.enabled = nxt);
    }
    if toggle_row(
        ui,
        "##ul_auto_cap",
        "Auto-capture when IT run finishes",
        cfg.auto_capture,
        w,
    ) {
        let nxt = !cfg.auto_capture;
        update_config(|c| c.auto_capture = nxt);
    }
    if toggle_row(
        ui,
        "##ul_auto_up",
        "Auto-upload to training.umaladder.moe",
        cfg.auto_upload,
        w,
    ) {
        let nxt = !cfg.auto_upload;
        update_config(|c| c.auto_upload = nxt);
    }
    if toggle_row(
        ui,
        "##ul_open",
        "Open run page in browser after upload",
        cfg.open_after_upload,
        w,
    ) {
        let nxt = !cfg.open_after_upload;
        update_config(|c| c.open_after_upload = nxt);
    }
    if toggle_row(
        ui,
        "##ul_toast",
        "Windows toast notifications",
        cfg.toast_notifications,
        w,
    ) {
        let nxt = !cfg.toast_notifications;
        update_config(|c| c.toast_notifications = nxt);
    }

    ui.dummy([0.0, 6.0]);

    // Primary action row
    let extract_lbl = if snap.busy {
        "Working\u{2026}"
    } else {
        "Extract & Upload IT Run"
    };
    if btn_primary(ui, "##ul_extract", extract_lbl) && !snap.busy {
        request_extract();
    }
    ui.same_line();
    if btn(ui, "##ul_get_tok", "Get Token") {
        open_url(TOKENS_PAGE_URL);
    }
    ui.same_line();
    if let Some(ref last_url) = snap.last_run_url {
        if btn(ui, "##ul_open_last", "Open Last Run") {
            open_url(last_url);
        }
    } else if btn(ui, "##ul_open_site", "Open Site") {
        open_url(&cfg.api_url);
    }
    ui.same_line();
    if btn(ui, "##ul_folder", "Folder") {
        let dir = captures_dir();
        let _ = std::fs::create_dir_all(&dir);
        let _ = std::process::Command::new("explorer.exe").arg(&dir).spawn();
    }

    ui.dummy([0.0, 8.0]);

    // API Token input + Save + Paste
    let Ok(mut st) = ui_state().lock() else {
        return;
    };
    if !st.initialized {
        st.token_buf = cfg.api_token.clone();
        st.url_buf = cfg.api_url.clone();
        st.initialized = true;
    }

    ui.text_colored(
        DIM,
        if cfg.has_token() {
            "IT Upload Token (configured):"
        } else {
            "IT Upload Token (paste from training.umaladder.moe/settings/tokens):"
        },
    );
    let input_w = (w - 150.0).max(120.0);
    ui.set_next_item_width(input_w);
    ui.input_text("##ul_token", &mut st.token_buf)
        .password(true)
        .hint("Paste API token")
        .build();
    ui.same_line();
    if btn(ui, "##ul_save_tok", "Save") {
        let tok = st.token_buf.trim().to_string();
        st.token_buf = tok.clone();
        update_config(|c| c.api_token = tok);
    }
    ui.same_line();
    if btn(ui, "##ul_paste_tok", "Paste") {
        let mut cb = crate::clipboard::WinClipboard;
        if let Some(clip) = cb.get() {
            let tok = clip.trim().to_string();
            if !tok.is_empty() {
                st.token_buf = tok.clone();
                update_config(|c| c.api_token = tok);
            }
        }
    }

    ui.dummy([0.0, 4.0]);
    let adv_lbl = if st.show_advanced {
        "Hide Server URL"
    } else {
        "Server URL (Advanced)"
    };
    if btn(ui, "##ul_adv", adv_lbl) {
        st.show_advanced = !st.show_advanced;
    }
    if st.show_advanced {
        ui.dummy([0.0, 4.0]);
        let url_w = (w - 145.0).max(120.0);
        ui.set_next_item_width(url_w);
        ui.input_text("##ul_url", &mut st.url_buf)
            .hint(DEFAULT_API_URL)
            .build();
        ui.same_line();
        if btn(ui, "##ul_save_url", "Save") {
            let u = st.url_buf.trim().trim_end_matches('/').to_string();
            let final_u = if u.is_empty() {
                DEFAULT_API_URL.to_string()
            } else {
                u
            };
            st.url_buf = final_u.clone();
            update_config(|c| c.api_url = final_u);
        }
        ui.same_line();
        if btn(ui, "##ul_reset_url", "Reset") {
            st.url_buf = DEFAULT_API_URL.to_string();
            update_config(|c| c.api_url = DEFAULT_API_URL.to_string());
        }
    }

    // Session summary + recent captures
    if snap.saved_count > 0 || !snap.history.is_empty() {
        ui.dummy([0.0, 8.0]);
        ui.separator();
        ui.dummy([0.0, 4.0]);
        {
            let _f = opt_semibold(ui, false);
            ui.text_colored(
                GOLD,
                &format!(
                    "Session Captures \u{00b7} {} saved \u{00b7} {} uploaded \u{00b7} {} dup",
                    snap.saved_count, snap.uploaded_count, snap.dup_count
                ),
            );
        }
        for (i, rec) in snap.history.iter().enumerate() {
            ui.dummy([0.0, 3.0]);
            text_wrapped_colored(ui, TEXT, &format!("{} \u{2014} {}", rec.filename, rec.summary));
            text_wrapped_colored(ui, kind_color(rec.kind), &rec.status);
            if let Some(ref url) = rec.url {
                ui.same_line();
                if btn(ui, &format!("##ul_open_{i}"), "Open") {
                    open_url(url);
                }
            } else if matches!(rec.kind, StatusKind::Error | StatusKind::Warn | StatusKind::Idle)
                && cfg.has_token()
                && !snap.busy
            {
                ui.same_line();
                if btn(ui, &format!("##ul_retry_{i}"), "Upload") {
                    retry_upload(rec.filename.clone(), rec.path.clone());
                }
            }
        }
    }
}
