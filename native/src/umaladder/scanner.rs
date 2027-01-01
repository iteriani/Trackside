//! Native IL2CPP GC heap scanner + field introspector for Independent Training (IT) runs.
//!
//! Produces byte-schema-compatible JSON matching `uma_it_plugin` v1.1.3 / `uma-it-extract.exe`
//! for `https://training.umaladder.moe/api/runs`:
//!   - `plugin_version`
//!   - `server` ("global" | "jp")
//!   - `GainInfo` (Gallop.ObscuredIdleSingleModeGainInfo)
//!   - `SupportCardGainInfo` (Gallop.ObscuredIdleSingleModeSupportCardGainInfo)
//!   - `SuccessionFactorGainInfo` (Gallop.ObscuredIdleSingleModeSuccessionFactorGainInfo)
//!   - `SingleModeChara` (best Gallop.SingleModeChara by highest `fans`, wrapped in 1-elem array)
//!   - `RaceHistory` (Gallop.SingleRaceHistory)
//!   - `IdleSingleModeRaceHistory` (Gallop.IdleSingleModeRaceHistory)
//!   - `CharaEffectLog` (Gallop.ObscuredCharaEffectLog)
//!   - `Parents` (Gallop.WorkTrainedCharaData.TrainedCharaData filtered by `_id` in SMC's
//!     `succession_trained_chara_id_1` / `_2`, including grandparent `<SuccessionCharaList>`)
//!   - `_scan_counts`
//!
//! SAFETY: Only call `capture_it_run()` on an IL2CPP-attached thread (the Unity main thread via
//! `ui_tempo`'s `TweenManager.Update` pump). `GcWorldGuard` guarantees `il2cpp_start_gc_world`
//! always runs even on early exit.

#![allow(dead_code)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::Foundation::HMODULE;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

// ── IL2CPP type enum constants (ECMA-335 / Unity IL2CPP) ─────────────────────
const IL2CPP_TYPE_BOOLEAN: i32 = 0x02;
const IL2CPP_TYPE_CHAR: i32 = 0x03;
const IL2CPP_TYPE_I1: i32 = 0x04;
const IL2CPP_TYPE_U1: i32 = 0x05;
const IL2CPP_TYPE_I2: i32 = 0x06;
const IL2CPP_TYPE_U2: i32 = 0x07;
const IL2CPP_TYPE_I4: i32 = 0x08;
const IL2CPP_TYPE_U4: i32 = 0x09;
const IL2CPP_TYPE_I8: i32 = 0x0A;
const IL2CPP_TYPE_U8: i32 = 0x0B;
const IL2CPP_TYPE_R4: i32 = 0x0C;
const IL2CPP_TYPE_R8: i32 = 0x0D;
const IL2CPP_TYPE_STRING: i32 = 0x0E;
const IL2CPP_TYPE_VALUETYPE: i32 = 0x11;
const IL2CPP_TYPE_CLASS: i32 = 0x12;
const IL2CPP_TYPE_GENERICINST: i32 = 0x15;
const IL2CPP_TYPE_SZARRAY: i32 = 0x1D;

const FIELD_ATTRIBUTE_STATIC: u32 = 0x0010;
const FIELD_ATTRIBUTE_LITERAL: u32 = 0x0040;

const OBOOL_FALSE: i32 = 181;
const OBOOL_TRUE: i32 = 213;

const MAX_JSON_DEPTH: u32 = 6;
const MAX_ARRAY_ELEMS: usize = 200;

/// Schema version tag emitted in the capture JSON (matches uma_it_plugin v1.1.3 parity).
pub const PLUGIN_VERSION_TAG: &str = "hachimi-v1.1.3";

fn ulog(msg: &str) {
    crate::tools::log(&format!("[umaladder] {msg}"));
}

// ── Local timestamp via kernel32!GetLocalTime ────────────────────────────────

#[repr(C)]
struct WinSystemTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[link(name = "kernel32")]
extern "system" {
    fn GetLocalTime(lp_system_time: *mut WinSystemTime);
}

pub fn local_timestamp_compact() -> String {
    let mut st = WinSystemTime {
        year: 0,
        month: 0,
        day_of_week: 0,
        day: 0,
        hour: 0,
        minute: 0,
        second: 0,
        milliseconds: 0,
    };
    unsafe {
        GetLocalTime(&mut st);
    }
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}",
        st.year, st.month, st.day, st.hour, st.minute, st.second
    )
}

// ── Ordered JSON value (preserves C# field declaration order) ────────────────

#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// Already escaped string contents (construct via `JsonValue::string`).
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn string(s: impl Into<String>) -> Self {
        Self::String(escape_json(&s.into()))
    }

    pub fn to_pretty(&self) -> String {
        let mut out = String::with_capacity(64 * 1024);
        self.write(&mut out, 0);
        out
    }

    fn write(&self, out: &mut String, indent: usize) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(i) => {
                let _ = write!(out, "{i}");
            }
            JsonValue::Float(f) => {
                if f.is_nan() || f.is_infinite() {
                    out.push_str("null");
                } else {
                    let _ = write!(out, "{f}");
                }
            }
            JsonValue::String(s) => {
                out.push('"');
                out.push_str(s);
                out.push('"');
            }
            JsonValue::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                let pad = "  ".repeat(indent + 1);
                let close_pad = "  ".repeat(indent);
                for (i, item) in items.iter().enumerate() {
                    out.push('\n');
                    out.push_str(&pad);
                    item.write(out, indent + 1);
                    if i + 1 < items.len() {
                        out.push(',');
                    }
                }
                out.push('\n');
                out.push_str(&close_pad);
                out.push(']');
            }
            JsonValue::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                let pad = "  ".repeat(indent + 1);
                let close_pad = "  ".repeat(indent);
                for (i, (k, v)) in entries.iter().enumerate() {
                    out.push('\n');
                    out.push_str(&pad);
                    out.push('"');
                    out.push_str(&escape_json(k));
                    out.push_str("\": ");
                    v.write(out, indent + 1);
                    if i + 1 < entries.len() {
                        out.push(',');
                    }
                }
                out.push('\n');
                out.push_str(&close_pad);
                out.push('}');
            }
        }
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

// ── Resolved IL2CPP GC + metadata symbols ────────────────────────────────────

type ChooseCb = unsafe extern "C" fn(objects: *mut *mut c_void, size: i32, userdata: *mut c_void);
type ReallocCb =
    unsafe extern "C" fn(handle: *mut c_void, size: usize, userdata: *mut c_void) -> *mut c_void;

#[allow(non_snake_case)]
struct Symbols {
    // Domain / assembly / image
    il2cpp_domain_get: unsafe extern "C" fn() -> *mut c_void,
    il2cpp_domain_get_assemblies:
        unsafe extern "C" fn(domain: *mut c_void, size: *mut usize) -> *const *mut c_void,
    il2cpp_assembly_get_image: unsafe extern "C" fn(assembly: *mut c_void) -> *const c_void,
    il2cpp_image_get_name: unsafe extern "C" fn(image: *const c_void) -> *const c_char,
    il2cpp_class_from_name: unsafe extern "C" fn(
        image: *const c_void,
        ns: *const c_char,
        name: *const c_char,
    ) -> *mut c_void,
    // GC liveness API (Unity 2021.2+)
    il2cpp_stop_gc_world: unsafe extern "C" fn(),
    il2cpp_start_gc_world: unsafe extern "C" fn(),
    il2cpp_unity_liveness_allocate_struct: unsafe extern "C" fn(
        klass: *mut c_void,
        filter: i32,
        cb: ChooseCb,
        userdata: *mut c_void,
        realloc: ReallocCb,
    ) -> *mut c_void,
    il2cpp_unity_liveness_calculation_from_statics: unsafe extern "C" fn(state: *mut c_void),
    il2cpp_unity_liveness_finalize: unsafe extern "C" fn(state: *mut c_void),
    il2cpp_unity_liveness_free_struct: unsafe extern "C" fn(state: *mut c_void),
    il2cpp_alloc: unsafe extern "C" fn(size: usize) -> *mut c_void,
    il2cpp_free: unsafe extern "C" fn(ptr: *mut c_void),
    // Reflection / metadata API
    il2cpp_class_get_fields:
        unsafe extern "C" fn(klass: *mut c_void, iter: *mut *mut c_void) -> *const c_void,
    il2cpp_field_get_name: unsafe extern "C" fn(field: *const c_void) -> *const c_char,
    il2cpp_field_get_type: unsafe extern "C" fn(field: *const c_void) -> *const c_void,
    il2cpp_field_get_offset: unsafe extern "C" fn(field: *const c_void) -> i32,
    il2cpp_field_get_flags: unsafe extern "C" fn(field: *const c_void) -> u32,
    il2cpp_type_get_type: unsafe extern "C" fn(ty: *const c_void) -> i32,
    il2cpp_type_get_class_or_element_class: unsafe extern "C" fn(ty: *const c_void) -> *mut c_void,
    il2cpp_class_get_name: unsafe extern "C" fn(klass: *mut c_void) -> *const c_char,
    il2cpp_class_get_namespace: unsafe extern "C" fn(klass: *mut c_void) -> *const c_char,
    il2cpp_class_value_size: unsafe extern "C" fn(klass: *mut c_void, align: *mut u32) -> u32,
    il2cpp_class_is_valuetype: unsafe extern "C" fn(klass: *mut c_void) -> bool,
    il2cpp_image_get_class_count: unsafe extern "C" fn(image: *const c_void) -> usize,
    il2cpp_image_get_class: unsafe extern "C" fn(image: *const c_void, idx: usize) -> *mut c_void,
    il2cpp_class_get_type: unsafe extern "C" fn(klass: *mut c_void) -> *const c_void,
    il2cpp_type_get_name: unsafe extern "C" fn(ty: *const c_void) -> *mut c_char,
    il2cpp_string_length: unsafe extern "C" fn(s: *mut c_void) -> i32,
    il2cpp_string_chars: unsafe extern "C" fn(s: *mut c_void) -> *const u16,
}

unsafe impl Send for Symbols {}
unsafe impl Sync for Symbols {}

static SYMS: OnceLock<Symbols> = OnceLock::new();

fn game_module() -> HMODULE {
    let w: Vec<u16> = "GameAssembly.dll\0".encode_utf16().collect();
    unsafe { GetModuleHandleW(w.as_ptr()) }
}

unsafe fn resolve_sym<T>(m: HMODULE, name: &'static str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let ptr = GetProcAddress(m, c.as_ptr() as *const u8)
        .ok_or_else(|| format!("missing IL2CPP export: {name}"))?;
    Ok(std::mem::transmute_copy::<_, T>(&ptr))
}

unsafe fn resolve_symbols() -> Result<&'static Symbols, String> {
    if let Some(s) = SYMS.get() {
        return Ok(s);
    }
    let m = game_module();
    if m.is_null() {
        return Err("GameAssembly.dll not loaded".into());
    }
    let s = Symbols {
        il2cpp_domain_get: resolve_sym(m, "il2cpp_domain_get")?,
        il2cpp_domain_get_assemblies: resolve_sym(m, "il2cpp_domain_get_assemblies")?,
        il2cpp_assembly_get_image: resolve_sym(m, "il2cpp_assembly_get_image")?,
        il2cpp_image_get_name: resolve_sym(m, "il2cpp_image_get_name")?,
        il2cpp_class_from_name: resolve_sym(m, "il2cpp_class_from_name")?,
        il2cpp_stop_gc_world: resolve_sym(m, "il2cpp_stop_gc_world")?,
        il2cpp_start_gc_world: resolve_sym(m, "il2cpp_start_gc_world")?,
        il2cpp_unity_liveness_allocate_struct: resolve_sym(
            m,
            "il2cpp_unity_liveness_allocate_struct",
        )?,
        il2cpp_unity_liveness_calculation_from_statics: resolve_sym(
            m,
            "il2cpp_unity_liveness_calculation_from_statics",
        )?,
        il2cpp_unity_liveness_finalize: resolve_sym(m, "il2cpp_unity_liveness_finalize")?,
        il2cpp_unity_liveness_free_struct: resolve_sym(m, "il2cpp_unity_liveness_free_struct")?,
        il2cpp_alloc: resolve_sym(m, "il2cpp_alloc")?,
        il2cpp_free: resolve_sym(m, "il2cpp_free")?,
        il2cpp_class_get_fields: resolve_sym(m, "il2cpp_class_get_fields")?,
        il2cpp_field_get_name: resolve_sym(m, "il2cpp_field_get_name")?,
        il2cpp_field_get_type: resolve_sym(m, "il2cpp_field_get_type")?,
        il2cpp_field_get_offset: resolve_sym(m, "il2cpp_field_get_offset")?,
        il2cpp_field_get_flags: resolve_sym(m, "il2cpp_field_get_flags")?,
        il2cpp_type_get_type: resolve_sym(m, "il2cpp_type_get_type")?,
        il2cpp_type_get_class_or_element_class: resolve_sym(
            m,
            "il2cpp_type_get_class_or_element_class",
        )?,
        il2cpp_class_get_name: resolve_sym(m, "il2cpp_class_get_name")?,
        il2cpp_class_get_namespace: resolve_sym(m, "il2cpp_class_get_namespace")?,
        il2cpp_class_value_size: resolve_sym(m, "il2cpp_class_value_size")?,
        il2cpp_class_is_valuetype: resolve_sym(m, "il2cpp_class_is_valuetype")?,
        il2cpp_image_get_class_count: resolve_sym(m, "il2cpp_image_get_class_count")?,
        il2cpp_image_get_class: resolve_sym(m, "il2cpp_image_get_class")?,
        il2cpp_class_get_type: resolve_sym(m, "il2cpp_class_get_type")?,
        il2cpp_type_get_name: resolve_sym(m, "il2cpp_type_get_name")?,
        il2cpp_string_length: resolve_sym(m, "il2cpp_string_length")?,
        il2cpp_string_chars: resolve_sym(m, "il2cpp_string_chars")?,
    };
    let _ = SYMS.set(s);
    Ok(SYMS.get().unwrap())
}

// ── Target class registry ────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct TargetClass {
    label: &'static str,
    class: *mut c_void,
    pick_by: Option<&'static str>,
}

unsafe impl Send for TargetClass {}
unsafe impl Sync for TargetClass {}

static TARGETS: OnceLock<Vec<TargetClass>> = OnceLock::new();

unsafe fn find_image(syms: &Symbols, want: &str) -> *const c_void {
    let dom = (syms.il2cpp_domain_get)();
    if dom.is_null() {
        return std::ptr::null();
    }
    let mut count: usize = 0;
    let asms = (syms.il2cpp_domain_get_assemblies)(dom, &mut count);
    if asms.is_null() {
        return std::ptr::null();
    }
    let want_dll = format!("{want}.dll");
    for i in 0..count {
        let asm = *asms.add(i);
        if asm.is_null() {
            continue;
        }
        let img = (syms.il2cpp_assembly_get_image)(asm);
        if img.is_null() {
            continue;
        }
        let nptr = (syms.il2cpp_image_get_name)(img);
        if nptr.is_null() {
            continue;
        }
        let name = CStr::from_ptr(nptr).to_string_lossy();
        if name.eq_ignore_ascii_case(want) || name.eq_ignore_ascii_case(&want_dll) {
            return img;
        }
    }
    std::ptr::null()
}

unsafe fn find_class_by_full_name(
    syms: &Symbols,
    image: *const c_void,
    target_full_name: &str,
) -> Option<*mut c_void> {
    if image.is_null() {
        return None;
    }
    let count = (syms.il2cpp_image_get_class_count)(image);
    for i in 0..count {
        let klass = (syms.il2cpp_image_get_class)(image, i);
        if klass.is_null() {
            continue;
        }
        let ty = (syms.il2cpp_class_get_type)(klass);
        if ty.is_null() {
            continue;
        }
        let name_ptr = (syms.il2cpp_type_get_name)(ty);
        if name_ptr.is_null() {
            continue;
        }
        let matches = CStr::from_ptr(name_ptr).to_string_lossy() == target_full_name;
        (syms.il2cpp_free)(name_ptr as *mut c_void);
        if matches {
            return Some(klass);
        }
    }
    None
}

unsafe fn find_class_in_all_images(syms: &Symbols, target_full_name: &str) -> Option<*mut c_void> {
    let dom = (syms.il2cpp_domain_get)();
    if dom.is_null() {
        return None;
    }
    let mut count: usize = 0;
    let asms = (syms.il2cpp_domain_get_assemblies)(dom, &mut count);
    if asms.is_null() {
        return None;
    }
    for i in 0..count {
        let asm = *asms.add(i);
        if asm.is_null() {
            continue;
        }
        let img = (syms.il2cpp_assembly_get_image)(asm);
        if let Some(k) = find_class_by_full_name(syms, img, target_full_name) {
            return Some(k);
        }
    }
    None
}

/// Resolve all IL2CPP symbols and the 8 target classes. Call once on an IL2CPP-attached thread (boot).
pub fn init() -> Result<(usize, usize), String> {
    if let Some(t) = TARGETS.get() {
        return Ok((t.len(), 8));
    }
    unsafe {
        let syms = resolve_symbols()?;
        let img_main = find_image(syms, "umamusume");
        let img_http = find_image(syms, "umamusume.Http");
        let ns_gallop = CString::new("Gallop").unwrap();

        let specs: [(&'static str, &'static str, *const c_void, Option<&'static str>); 7] = [
            ("GainInfo", "ObscuredIdleSingleModeGainInfo", img_main, None),
            (
                "SupportCardGainInfo",
                "ObscuredIdleSingleModeSupportCardGainInfo",
                img_main,
                None,
            ),
            (
                "SuccessionFactorGainInfo",
                "ObscuredIdleSingleModeSuccessionFactorGainInfo",
                img_main,
                None,
            ),
            ("SingleModeChara", "SingleModeChara", img_http, Some("fans")),
            ("RaceHistory", "SingleRaceHistory", img_http, None),
            (
                "IdleSingleModeRaceHistory",
                "IdleSingleModeRaceHistory",
                img_http,
                None,
            ),
            ("CharaEffectLog", "ObscuredCharaEffectLog", img_main, None),
        ];

        let mut list = Vec::with_capacity(8);
        for (label, cls_name, preferred_img, pick_by) in specs {
            let cname = CString::new(cls_name).unwrap();
            let mut klass = if !preferred_img.is_null() {
                (syms.il2cpp_class_from_name)(preferred_img, ns_gallop.as_ptr(), cname.as_ptr())
            } else {
                std::ptr::null_mut()
            };
            if klass.is_null() {
                klass = crate::il2cpp::class(&format!("Gallop.{cls_name}"));
            }
            if klass.is_null() {
                ulog(&format!("target class not resolved: Gallop.{cls_name}"));
                continue;
            }
            list.push(TargetClass {
                label,
                class: klass,
                pick_by,
            });
        }

        // Parents — match Frida's `image.classes` flattened type name lookup.
        let parents = find_class_by_full_name(
            syms,
            img_main,
            "Gallop.WorkTrainedCharaData.TrainedCharaData",
        )
        .or_else(|| {
            find_class_in_all_images(syms, "Gallop.WorkTrainedCharaData.TrainedCharaData")
        });
        if let Some(p_klass) = parents {
            list.push(TargetClass {
                label: "Parents",
                class: p_klass,
                pick_by: None,
            });
        } else {
            ulog("target class not resolved: Gallop.WorkTrainedCharaData.TrainedCharaData");
        }

        let resolved = list.len();
        if resolved == 0 {
            return Err("no IT target classes resolved".into());
        }
        let _ = TARGETS.set(list);
        ulog(&format!("resolved {resolved}/8 IT target classes"));
        Ok((resolved, 8))
    }
}

pub fn resolved_count() -> usize {
    TARGETS.get().map(|t| t.len()).unwrap_or(0)
}

// ── GC Heap Liveness Scan ────────────────────────────────────────────────────

struct ScanContext {
    syms: &'static Symbols,
    allocs: Vec<(*mut c_void, usize)>,
    matches: Vec<*mut c_void>,
}

unsafe extern "C" fn choose_cb(objects: *mut *mut c_void, size: i32, userdata: *mut c_void) {
    if objects.is_null() || size <= 0 || userdata.is_null() {
        return;
    }
    let ctx = &mut *(userdata as *mut ScanContext);
    for i in 0..(size as isize) {
        let p = *objects.offset(i);
        if !p.is_null() {
            ctx.matches.push(p);
        }
    }
}

unsafe extern "C" fn realloc_cb(
    handle: *mut c_void,
    size: usize,
    userdata: *mut c_void,
) -> *mut c_void {
    let ctx = &mut *(userdata as *mut ScanContext);
    let syms = ctx.syms;

    if !handle.is_null() && size == 0 {
        (syms.il2cpp_free)(handle);
        ctx.allocs.retain(|(p, _)| *p != handle);
        return std::ptr::null_mut();
    }

    if handle.is_null() {
        let new = (syms.il2cpp_alloc)(size);
        if !new.is_null() {
            ctx.allocs.push((new, size));
        }
        return new;
    }

    let new = (syms.il2cpp_alloc)(size);
    if new.is_null() {
        return std::ptr::null_mut();
    }
    let old_size = ctx
        .allocs
        .iter()
        .find(|(p, _)| *p == handle)
        .map(|(_, s)| *s)
        .unwrap_or(0);
    let copy_len = old_size.min(size);
    if copy_len > 0 {
        std::ptr::copy_nonoverlapping(handle as *const u8, new as *mut u8, copy_len);
    }
    (syms.il2cpp_free)(handle);
    ctx.allocs.retain(|(p, _)| *p != handle);
    ctx.allocs.push((new, size));
    new
}

/// RAII guard guaranteeing `il2cpp_start_gc_world` always runs after `il2cpp_stop_gc_world`.
struct GcWorldGuard {
    start_fn: unsafe extern "C" fn(),
}

impl Drop for GcWorldGuard {
    fn drop(&mut self) {
        unsafe {
            (self.start_fn)();
        }
    }
}

unsafe fn scan_class(syms: &'static Symbols, class: *mut c_void) -> Result<Vec<*mut c_void>, String> {
    let mut ctx = ScanContext {
        syms,
        allocs: Vec::with_capacity(256),
        matches: Vec::with_capacity(2048),
    };

    let state = {
        (syms.il2cpp_stop_gc_world)();
        let _guard = GcWorldGuard {
            start_fn: syms.il2cpp_start_gc_world,
        };
        let state = (syms.il2cpp_unity_liveness_allocate_struct)(
            class,
            0,
            choose_cb,
            &mut ctx as *mut _ as *mut c_void,
            realloc_cb,
        );
        if !state.is_null() {
            (syms.il2cpp_unity_liveness_calculation_from_statics)(state);
            (syms.il2cpp_unity_liveness_finalize)(state);
        }
        state
    };

    if state.is_null() {
        for (ptr, _) in ctx.allocs.drain(..) {
            (syms.il2cpp_free)(ptr);
        }
        return Err("il2cpp_unity_liveness_allocate_struct returned null".into());
    }
    (syms.il2cpp_unity_liveness_free_struct)(state);

    for (ptr, _) in ctx.allocs.drain(..) {
        (syms.il2cpp_free)(ptr);
    }
    Ok(ctx.matches)
}

// ── Field Introspection & Obscured Decoding ──────────────────────────────────

struct FieldDesc {
    name: String,
    type_enum: i32,
    type_ptr: *const c_void,
    offset: i32,
}

unsafe fn describe_fields(syms: &Symbols, class: *mut c_void) -> Result<Vec<FieldDesc>, String> {
    let mut out = Vec::new();
    let mut iter: *mut c_void = std::ptr::null_mut();
    for _ in 0..4096 {
        let f = (syms.il2cpp_class_get_fields)(class, &mut iter);
        if f.is_null() {
            return Ok(out);
        }
        let flags = (syms.il2cpp_field_get_flags)(f);
        if flags & (FIELD_ATTRIBUTE_STATIC | FIELD_ATTRIBUTE_LITERAL) != 0 {
            continue;
        }
        let name_ptr = (syms.il2cpp_field_get_name)(f);
        if name_ptr.is_null() {
            continue;
        }
        let name = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
        let ty = (syms.il2cpp_field_get_type)(f);
        let type_enum = if ty.is_null() {
            0
        } else {
            (syms.il2cpp_type_get_type)(ty)
        };
        let offset = (syms.il2cpp_field_get_offset)(f);
        out.push(FieldDesc {
            name,
            type_enum,
            type_ptr: ty,
            offset,
        });
    }
    Err("il2cpp_class_get_fields exceeded 4096 iterations".into())
}

unsafe fn read_ref(obj: *mut c_void, offset: i32) -> *mut c_void {
    *((obj as *const u8).offset(offset as isize) as *const *mut c_void)
}

static OBSCURED_CACHE: OnceLock<Mutex<Vec<(usize, Option<(i32, i32)>)>>> = OnceLock::new();

unsafe fn obscured_offsets_for(syms: &Symbols, klass: *mut c_void) -> Option<(i32, i32)> {
    let key_addr = klass as usize;
    let cache = OBSCURED_CACHE.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(g) = cache.lock() {
        for (k, off) in g.iter() {
            if *k == key_addr {
                return *off;
            }
        }
    }
    let fields = describe_fields(syms, klass).ok()?;
    let mut hidden = None;
    let mut key = None;
    for f in &fields {
        if f.name == "hiddenValue" {
            hidden = Some(f.offset);
        } else if f.name == "currentCryptoKey" {
            key = Some(f.offset);
        }
    }
    let result = match (hidden, key) {
        (Some(h), Some(k)) => Some((h, k)),
        _ => None,
    };
    if let Ok(mut g) = cache.lock() {
        g.push((key_addr, result));
    }
    result
}

unsafe fn obscured_int_as_bool(syms: &Symbols, v: i32, klass: *mut c_void) -> Option<JsonValue> {
    let name_ptr = (syms.il2cpp_class_get_name)(klass);
    if name_ptr.is_null() {
        return None;
    }
    let name = CStr::from_ptr(name_ptr).to_bytes();
    if !name.ends_with(b"ObscuredBool") {
        return None;
    }
    Some(match v {
        OBOOL_TRUE => JsonValue::Bool(true),
        OBOOL_FALSE => JsonValue::Bool(false),
        _ => JsonValue::Null,
    })
}

unsafe fn try_decode_obscured_int(syms: &Symbols, obj: *mut c_void) -> Option<i32> {
    if obj.is_null() {
        return None;
    }
    let klass = *(obj as *const *mut c_void);
    if klass.is_null() {
        return None;
    }
    let (h_off, k_off) = obscured_offsets_for(syms, klass)?;
    let hidden = *((obj as *const u8).offset(h_off as isize) as *const i32);
    let key = *((obj as *const u8).offset(k_off as isize) as *const i32);
    Some(hidden ^ key)
}

unsafe fn try_decode_inline_obscured_int(
    syms: &Symbols,
    container: *mut c_void,
    struct_offset: i32,
    struct_class: *mut c_void,
) -> Option<i32> {
    let (h_off, k_off) = obscured_offsets_for(syms, struct_class)?;
    const HDR: i32 = 16;
    let (h_use, k_use) = if h_off >= HDR && k_off >= HDR {
        (h_off - HDR, k_off - HDR)
    } else {
        (h_off, k_off)
    };
    let base = (container as *const u8).offset(struct_offset as isize);
    let hidden = *(base.offset(h_use as isize) as *const i32);
    let key = *(base.offset(k_use as isize) as *const i32);
    Some(hidden ^ key)
}

unsafe fn decode_field_as_obscured(
    syms: &Symbols,
    container: *mut c_void,
    f: &FieldDesc,
) -> Option<i32> {
    match f.type_enum {
        IL2CPP_TYPE_CLASS => {
            let ptr = read_ref(container, f.offset);
            try_decode_obscured_int(syms, ptr)
        }
        IL2CPP_TYPE_VALUETYPE => {
            if f.type_ptr.is_null() {
                return None;
            }
            let sc = (syms.il2cpp_type_get_class_or_element_class)(f.type_ptr);
            if sc.is_null() {
                return None;
            }
            try_decode_inline_obscured_int(syms, container, f.offset, sc)
        }
        _ => None,
    }
}

unsafe fn try_decode_signed_int(syms: &Symbols, obj: *mut c_void) -> Option<i32> {
    if obj.is_null() {
        return None;
    }
    let klass = *(obj as *const *mut c_void);
    if klass.is_null() {
        return None;
    }
    let fields = describe_fields(syms, klass).ok()?;
    let mut sign = None;
    let mut value = None;
    for f in &fields {
        let is_sign = f.name == "<Sign>k__BackingField";
        let is_value = f.name == "<Value>k__BackingField";
        if !is_sign && !is_value {
            continue;
        }
        let decoded = decode_field_as_obscured(syms, obj, f);
        if is_sign {
            sign = decoded;
        } else {
            value = decoded;
        }
        if sign.is_some() && value.is_some() {
            break;
        }
    }
    let (s, v) = (sign?, value?);
    Some(if s < 0 { -v } else { v })
}

unsafe fn pick_best_by_int_field(
    syms: &Symbols,
    matches: &[*mut c_void],
    field_name: &str,
) -> Option<(*mut c_void, i32)> {
    if matches.is_empty() {
        return None;
    }
    let klass = *(matches[0] as *const *mut c_void);
    if klass.is_null() {
        return None;
    }
    let fields = describe_fields(syms, klass).ok()?;
    let f = fields.iter().find(|f| f.name == field_name)?;
    if f.type_enum != IL2CPP_TYPE_I4 {
        return None;
    }
    let mut best = matches[0];
    let mut best_val = *((best as *const u8).offset(f.offset as isize) as *const i32);
    for &obj in &matches[1..] {
        let val = *((obj as *const u8).offset(f.offset as isize) as *const i32);
        if val > best_val {
            best_val = val;
            best = obj;
        }
    }
    Some((best, best_val))
}

unsafe fn decode_string(syms: &Symbols, s: *mut c_void) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let len = (syms.il2cpp_string_length)(s);
    if len < 0 || len > 1_000_000 {
        return None;
    }
    let chars = (syms.il2cpp_string_chars)(s);
    if chars.is_null() {
        return None;
    }
    let slice = std::slice::from_raw_parts(chars, len as usize);
    Some(String::from_utf16_lossy(slice))
}

unsafe fn value_primitive_json(obj: *mut c_void, offset: i32, type_enum: i32) -> Option<JsonValue> {
    let at = (obj as *const u8).offset(offset as isize);
    match type_enum {
        IL2CPP_TYPE_BOOLEAN => Some(JsonValue::Bool(*(at as *const u8) != 0)),
        IL2CPP_TYPE_I1 => Some(JsonValue::Int(*(at as *const i8) as i64)),
        IL2CPP_TYPE_U1 => Some(JsonValue::Int(*(at as *const u8) as i64)),
        IL2CPP_TYPE_I2 => Some(JsonValue::Int(*(at as *const i16) as i64)),
        IL2CPP_TYPE_U2 => Some(JsonValue::Int(*(at as *const u16) as i64)),
        IL2CPP_TYPE_I4 => Some(JsonValue::Int(*(at as *const i32) as i64)),
        IL2CPP_TYPE_U4 => Some(JsonValue::Int(*(at as *const u32) as i64)),
        IL2CPP_TYPE_I8 => Some(JsonValue::Int(*(at as *const i64))),
        IL2CPP_TYPE_U8 => Some(JsonValue::Int(*(at as *const u64) as i64)),
        IL2CPP_TYPE_R4 => Some(JsonValue::Float(*(at as *const f32) as f64)),
        IL2CPP_TYPE_R8 => Some(JsonValue::Float(*(at as *const f64))),
        IL2CPP_TYPE_CHAR => Some(JsonValue::Int(*(at as *const u16) as i64)),
        _ => None,
    }
}

unsafe fn walk_object(syms: &Symbols, obj: *mut c_void, depth: u32) -> JsonValue {
    if obj.is_null() {
        return JsonValue::Null;
    }
    let klass = *(obj as *const *mut c_void);
    if klass.is_null() {
        return JsonValue::Null;
    }
    let Ok(fields) = describe_fields(syms, klass) else {
        return JsonValue::Null;
    };
    let mut entries = Vec::with_capacity(fields.len());
    for f in &fields {
        entries.push((f.name.clone(), value_for_field(syms, obj, f, depth, false)));
    }
    JsonValue::Object(entries)
}

unsafe fn walk_inline(
    syms: &Symbols,
    container: *mut c_void,
    offset: i32,
    struct_class: *mut c_void,
    depth: u32,
) -> JsonValue {
    let Ok(fields) = describe_fields(syms, struct_class) else {
        return JsonValue::Null;
    };
    let base = (container as *const u8).offset(offset as isize) as *mut c_void;
    let mut entries = Vec::with_capacity(fields.len());
    for f in &fields {
        entries.push((f.name.clone(), value_for_field(syms, base, f, depth, true)));
    }
    JsonValue::Object(entries)
}

unsafe fn walk_array(
    syms: &Symbols,
    array_ptr: *mut c_void,
    array_type_ptr: *const c_void,
    depth: u32,
) -> JsonValue {
    let len = *((array_ptr as *const u8).offset(24) as *const usize);
    if len == 0 {
        return JsonValue::Array(Vec::new());
    }
    if array_type_ptr.is_null() {
        return JsonValue::Null;
    }
    let elem_class = (syms.il2cpp_type_get_class_or_element_class)(array_type_ptr);
    if elem_class.is_null() {
        return JsonValue::Null;
    }
    let is_value = (syms.il2cpp_class_is_valuetype)(elem_class);
    let stride: usize = if is_value {
        (syms.il2cpp_class_value_size)(elem_class, std::ptr::null_mut()) as usize
    } else {
        8
    };
    let data_start = (array_ptr as *const u8).offset(32);
    let take = len.min(MAX_ARRAY_ELEMS);
    let mut items = Vec::with_capacity(take);
    for i in 0..take {
        let slot = data_start.offset((i * stride) as isize);
        let item = if is_value {
            if let Some(v) = try_decode_inline_obscured_int(syms, slot as *mut c_void, 0, elem_class)
            {
                if let Some(b) = obscured_int_as_bool(syms, v, elem_class) {
                    b
                } else {
                    JsonValue::Int(v as i64)
                }
            } else {
                walk_inline(syms, slot as *mut c_void, 0, elem_class, depth)
            }
        } else {
            let elem_ptr = *(slot as *const *mut c_void);
            if depth + 1 >= MAX_JSON_DEPTH {
                JsonValue::Null
            } else {
                walk_object(syms, elem_ptr, depth + 1)
            }
        };
        items.push(item);
    }
    JsonValue::Array(items)
}

unsafe fn value_for_field(
    syms: &Symbols,
    container: *mut c_void,
    f: &FieldDesc,
    depth: u32,
    inline: bool,
) -> JsonValue {
    const HDR: i32 = 16;
    let use_off = if inline && f.offset >= HDR {
        f.offset - HDR
    } else {
        f.offset
    };

    if let Some(v) = value_primitive_json(container, use_off, f.type_enum) {
        return v;
    }

    match f.type_enum {
        IL2CPP_TYPE_STRING => {
            let ptr = read_ref(container, use_off);
            match decode_string(syms, ptr) {
                Some(s) => JsonValue::string(s),
                None => JsonValue::Null,
            }
        }
        IL2CPP_TYPE_CLASS => {
            let ptr = read_ref(container, use_off);
            if ptr.is_null() {
                return JsonValue::Null;
            }
            if let Some(v) = try_decode_obscured_int(syms, ptr) {
                let klass = *(ptr as *const *mut c_void);
                if let Some(b) = obscured_int_as_bool(syms, v, klass) {
                    return b;
                }
                return JsonValue::Int(v as i64);
            }
            if let Some(v) = try_decode_signed_int(syms, ptr) {
                return JsonValue::Int(v as i64);
            }
            if depth + 1 >= MAX_JSON_DEPTH {
                return JsonValue::Null;
            }
            walk_object(syms, ptr, depth + 1)
        }
        IL2CPP_TYPE_VALUETYPE => {
            if f.type_ptr.is_null() {
                return JsonValue::Null;
            }
            let struct_class = (syms.il2cpp_type_get_class_or_element_class)(f.type_ptr);
            if struct_class.is_null() {
                return JsonValue::Null;
            }
            if let Some(v) = try_decode_inline_obscured_int(syms, container, use_off, struct_class)
            {
                if let Some(b) = obscured_int_as_bool(syms, v, struct_class) {
                    return b;
                }
                return JsonValue::Int(v as i64);
            }
            if depth + 1 >= MAX_JSON_DEPTH {
                return JsonValue::Null;
            }
            walk_inline(syms, container, use_off, struct_class, depth + 1)
        }
        IL2CPP_TYPE_GENERICINST => {
            if f.type_ptr.is_null() {
                return JsonValue::Null;
            }
            let generic_class = (syms.il2cpp_type_get_class_or_element_class)(f.type_ptr);
            if generic_class.is_null() {
                return JsonValue::Null;
            }
            if (syms.il2cpp_class_is_valuetype)(generic_class) {
                if depth + 1 >= MAX_JSON_DEPTH {
                    return JsonValue::Null;
                }
                walk_inline(syms, container, use_off, generic_class, depth + 1)
            } else {
                let ptr = read_ref(container, use_off);
                if ptr.is_null() || depth + 1 >= MAX_JSON_DEPTH {
                    return JsonValue::Null;
                }
                walk_object(syms, ptr, depth + 1)
            }
        }
        IL2CPP_TYPE_SZARRAY => {
            let ptr = read_ref(container, use_off);
            if ptr.is_null() {
                return JsonValue::Array(Vec::new());
            }
            walk_array(syms, ptr, f.type_ptr, depth + 1)
        }
        _ => JsonValue::Null,
    }
}

// ── Helpers for metadata / filename / dedup ──────────────────────────────────

pub fn extract_int_field(obj: &JsonValue, key: &str) -> Option<i64> {
    let JsonValue::Object(entries) = obj else {
        return None;
    };
    for (k, v) in entries {
        if k == key {
            if let JsonValue::Int(i) = v {
                return Some(*i);
            }
        }
    }
    None
}

fn extract_succession_ids(smc: &JsonValue) -> Option<[i64; 2]> {
    let id1 = extract_int_field(smc, "succession_trained_chara_id_1")?;
    let id2 = extract_int_field(smc, "succession_trained_chara_id_2")?;
    if id1 > 0 && id2 > 0 {
        Some([id1, id2])
    } else {
        None
    }
}

pub fn build_extractor_filename(smc: &JsonValue, ts: &str) -> Option<String> {
    let scenario_id = extract_int_field(smc, "scenario_id")?;
    let card_id = extract_int_field(smc, "card_id")?;
    if scenario_id <= 0 || card_id <= 0 {
        return None;
    }
    Some(format!("{ts}_scen{scenario_id}_uma{card_id}.json"))
}

pub fn server_of_exe(exe_name: &str) -> Option<&'static str> {
    match exe_name.to_ascii_lowercase().as_str() {
        "umamusumeprettyderby.exe" => Some("global"),
        "umamusume.exe" | "umamusumeprettyderby_jpn.exe" => Some("jp"),
        _ => None,
    }
}

fn build_run_fingerprint(smc: &JsonValue) -> String {
    let g = |k: &str| extract_int_field(smc, k).unwrap_or(0);
    format!(
        "s{}:c{}:id{}:f{}:{}/{}/{}/{}/{}:sp{}",
        g("scenario_id"),
        g("card_id"),
        g("single_mode_chara_id"),
        g("fans"),
        g("speed"),
        g("stamina"),
        g("power"),
        g("guts"),
        g("wiz"),
        g("skill_point"),
    )
}

// ── Public Capture Entry Point ───────────────────────────────────────────────

pub struct CaptureOutput {
    pub filename: String,
    pub bytes: Vec<u8>,
    pub fingerprint: String,
    pub summary: String,
}

pub enum CaptureError {
    /// Training Log popup is not currently open (no GainInfo / template SMC).
    NoRunFound,
    /// Technical / initialization failure.
    Other(String),
}

/// Scan the live IL2CPP GC heap once and serialize an Independent Training run to the exact
/// JSON schema accepted by `training.umaladder.moe/api/runs`.
///
/// MUST be called on an IL2CPP-attached thread (the Unity main thread).
pub fn capture_it_run() -> Result<CaptureOutput, CaptureError> {
    let syms = SYMS
        .get()
        .ok_or_else(|| CaptureError::Other("IL2CPP symbols not initialized".into()))?;
    let targets = TARGETS
        .get()
        .ok_or_else(|| CaptureError::Other("target classes not initialized".into()))?;
    if targets.is_empty() {
        return Err(CaptureError::Other("no target classes resolved".into()));
    }

    let mut root: Vec<(String, JsonValue)> = Vec::with_capacity(12);
    root.push((
        "plugin_version".into(),
        JsonValue::string(PLUGIN_VERSION_TAG),
    ));

    if let Some(server) = std::env::current_exe()
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .and_then(|n| server_of_exe(&n))
    {
        root.push(("server".into(), JsonValue::string(server)));
    }

    let mut smc_walked: Option<JsonValue> = None;
    let mut parent_id_filter: Option<[i64; 2]> = None;
    let mut gain_info_count: usize = 0;
    let mut per_class_counts: Vec<(String, JsonValue)> = Vec::with_capacity(targets.len());

    for target in targets {
        if target.class.is_null() {
            continue;
        }
        let matches = unsafe { scan_class(syms, target.class) }
            .map_err(|e| CaptureError::Other(format!("scan [{}]: {e}", target.label)))?;

        if target.label == "GainInfo" {
            gain_info_count = matches.len();
        }

        per_class_counts.push((
            target.label.to_string(),
            JsonValue::Int(matches.len() as i64),
        ));

        if matches.is_empty() {
            root.push((target.label.to_string(), JsonValue::Null));
            continue;
        }

        let value = match target.pick_by {
            Some(field_name) => {
                let picked = unsafe {
                    pick_best_by_int_field(syms, &matches, field_name)
                        .map(|(p, _)| p)
                        .unwrap_or(matches[0])
                };
                let walked = unsafe { walk_object(syms, picked, 0) };
                if target.label == "SingleModeChara" {
                    parent_id_filter = extract_succession_ids(&walked);
                    smc_walked = Some(walked.clone());
                }
                JsonValue::Array(vec![walked])
            }
            None if target.label == "Parents" => {
                let filter = parent_id_filter;
                let items: Vec<JsonValue> = matches
                    .iter()
                    .map(|&obj| unsafe { walk_object(syms, obj, 0) })
                    .filter(|v| {
                        let Some(ids) = filter else {
                            return true;
                        };
                        extract_int_field(v, "_id")
                            .map(|id| ids.contains(&id))
                            .unwrap_or(false)
                    })
                    .collect();
                JsonValue::Array(items)
            }
            None => {
                let items: Vec<JsonValue> = matches
                    .iter()
                    .map(|&obj| unsafe { walk_object(syms, obj, 0) })
                    .collect();
                JsonValue::Array(items)
            }
        };

        root.push((target.label.to_string(), value));
    }

    root.push(("_scan_counts".into(), JsonValue::Object(per_class_counts)));

    // Require BOTH live GainInfo (proves IT Training Log data is hydrated, not a manual career's
    // lingering SingleModeChara) AND valid non-zero scenario_id + card_id on SingleModeChara.
    if gain_info_count == 0 {
        return Err(CaptureError::NoRunFound);
    }
    let Some(smc) = smc_walked.as_ref() else {
        return Err(CaptureError::NoRunFound);
    };
    let ts = local_timestamp_compact();
    let Some(filename) = build_extractor_filename(smc, &ts) else {
        return Err(CaptureError::NoRunFound);
    };

    let fingerprint = build_run_fingerprint(smc);
    let g = |k: &str| extract_int_field(smc, k).unwrap_or(0);
    let summary = format!(
        "scen {} · card {} · {}/{}/{}/{}/{} · {} sp · {} fans",
        g("scenario_id"),
        g("card_id"),
        g("speed"),
        g("stamina"),
        g("power"),
        g("guts"),
        g("wiz"),
        g("skill_point"),
        g("fans"),
    );

    let json = JsonValue::Object(root).to_pretty();
    Ok(CaptureOutput {
        filename,
        bytes: json.into_bytes(),
        fingerprint,
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_of_exe_maps_known_clients() {
        assert_eq!(server_of_exe("UmamusumePrettyDerby.exe"), Some("global"));
        assert_eq!(server_of_exe("umamusume.exe"), Some("jp"));
        assert_eq!(server_of_exe("UmamusumePrettyDerby_Jpn.exe"), Some("jp"));
        assert_eq!(server_of_exe("other.exe"), None);
    }

    #[test]
    fn extractor_filename_requires_positive_ids() {
        let valid = JsonValue::Object(vec![
            ("scenario_id".into(), JsonValue::Int(5)),
            ("card_id".into(), JsonValue::Int(101402)),
        ]);
        assert_eq!(
            build_extractor_filename(&valid, "20261226T221500").as_deref(),
            Some("20261226T221500_scen5_uma101402.json")
        );

        let template = JsonValue::Object(vec![
            ("scenario_id".into(), JsonValue::Int(0)),
            ("card_id".into(), JsonValue::Int(101402)),
        ]);
        assert_eq!(build_extractor_filename(&template, "20261226T221500"), None);
    }

    #[test]
    fn ordered_json_escapes_and_formats_cleanly() {
        let v = JsonValue::Object(vec![
            ("plugin_version".into(), JsonValue::string(PLUGIN_VERSION_TAG)),
            ("ok".into(), JsonValue::Bool(true)),
            ("arr".into(), JsonValue::Array(vec![JsonValue::Int(1), JsonValue::Null])),
            ("escaped".into(), JsonValue::string("a\"b\\c\nd")),
        ]);
        let s = v.to_pretty();
        let parsed: serde_json::Value = serde_json::from_str(&s).expect("valid json");
        assert_eq!(parsed["plugin_version"], PLUGIN_VERSION_TAG);
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["escaped"], "a\"b\\c\nd");
    }
}
