// Enhanced H3 view (task === "enhancedh3"): a sentence plus up to 9 pictures,
// 3 clips and 3 sounds go to OpenH3-IR (routes/enhancedh3NG.py), which writes
// the brief; it comes back as one editable prompt per 5 s chained window.
// Render posts the (edited) prompts to the H3 view's POST /api/ng/h3/generate
// and polls its job; see ENHANCED_H3_PLAN.md for what comes after.
(function () {
  "use strict";

  var API = "/api/ng/enhanced-h3";
  var els = {};
  var inited = false;
  var options = null;
  var items = { image: [], video: [], audio: [] };
  var lastBrief = null;
  var busy = false;
  var lastDone = null;    // job id of the latest finished render: what Extend continues
  var extendFrom = null;  // job id being continued; null = a normal brief and render

  var LABEL = { image: "Picture", video: "Clip", audio: "Sound" };
  var ACCEPT = { image: "image/", video: "video/", audio: "audio/" };

  function $(id) { return document.getElementById(id); }

  function refreshEls() {
    ["pane", "main", "status", "intent", "tray", "file", "refnote", "seconds", "shots", "aspect",
      "creativity", "director", "effort", "seed", "line", "speaker", "language", "delivery",
      "silent", "cont", "improv", "write", "writer", "msg", "result", "summary", "diag", "windows", "change", "refine",
      "quality", "speed", "render", "stop", "hybrid", "lowmem", "refmod-on", "refmod-block", "refmod-note", "refmod-rows", "refmod-add", "renderstatus", "progress", "video", "extend", "extendnote", "rerolls", "upscale", "sharp", "finish", "keepfaces", "assetpick", "assetadd", "usepacks"
    ].forEach(function (k) { els[k] = $("ng-enhancedh3-" + k); });
  }

  function setMsg(text) { if (els.msg) els.msg.textContent = text || ""; }

  function limit(kind) {
    var m = (options && options.limits && options.limits.max_assets) || {};
    return { image: m.images || 9, video: m.videos || 3, audio: m.audios || 3 }[kind];
  }

  function fillSelect(sel, values, pick) {
    var keep = sel.value;
    values.forEach(function (v) {
      var o = document.createElement("option");
      o.value = typeof v === "string" ? v : v.id;
      o.textContent = typeof v === "string" ? v : v.name;
      sel.appendChild(o);
    });
    sel.value = keep || pick || "";
  }

  var flexOk = { plain: true, ref: true };
  var refmodUi = null;           // static/h3RefmodsNG.js, driven by the checkbox below it
  var refmodModel = { value: "" }; // that module asks "is the Ref2VA model picked?"; here the checkbox answers

  function refmodOn() { return !!(els["refmod-on"] && els["refmod-on"].checked); }

  // Flex cannot be used with a RefMod, and needs its adapter file: keep the dropdown honest.
  function syncSpeedChoices() {
    var opt = els.speed.querySelector('option[value="flex"]');
    var available = flexOk.plain || flexOk.ref;
    opt.disabled = !available || refmodOn();
    opt.title = !available ? "The Pika H3 Flex adapter is not built here, or the runner is too old. See the H3 view."
      : refmodOn() ? "Flex does not combine with a RefMod" : "";
    if (opt.disabled && els.speed.value === "flex") els.speed.value = "fast";
    syncHybrid();
  }

  // The hybrid look is a Ref2VA-with-pictures render: not with Flex, and not with a RefMod.
  function syncHybrid() {
    if (!els.hybrid) return;
    var blocked = els.speed.value === "flex" || refmodOn();
    els.hybrid.disabled = blocked;
    if (blocked) els.hybrid.value = "";
  }

  function onRefmodToggle() {
    var on = refmodOn();
    refmodModel.value = on ? "h3ref" : "";
    els["refmod-block"].hidden = !on;
    syncSpeedChoices();
    if (!on) { refmodUi.sync(); return; }
    refmodUi.ensureLoaded().then(function () {
      if (refmodOn() && !els["refmod-rows"].children.length && refmodUi.hasRoom()) refmodUi.addRow();
      refmodUi.sync();
    });
  }

  // Flex needs Pika's adapter file and a runner that has it; with references it needs the Ref2VA one.
  function loadFlex() {
    fetch("/api/ng/h3/status").then(function (r) { return r.json(); }).then(function (h) {
      flexOk.plain = !!(h.flex_ok && h.flex_supported);
      flexOk.ref = !!(h.flex_ref2va_ok && h.flex_supported);
      if (els.lowmem) {
        els.lowmem.disabled = !h.low_memory_supported;
        if (!h.low_memory_supported) els.lowmem.checked = false;
      }
      syncSpeedChoices();
    }).catch(function () {});
  }

  function loadOptions() {
    loadFlex();
    loadFinish();
    fetch(API + "/status").then(function (r) { return r.json(); }).then(function (s) {
      els.status.textContent = !s.ok ? s.error || "Compiler not running."
        : s.llm ? "Compiler ready (" + s.profile + ")." : "Compiler is up but can't reach its language model.";
    });
    fetch(API + "/options").then(function (r) { return r.json(); }).then(function (o) {
      if (o.error) return;
      options = o;
      if (!els.aspect.options.length) {
        fillSelect(els.aspect, o.limits.aspects, "16:9");
        fillSelect(els.creativity, o.limits.creativity, "balanced");
        fillSelect(els.effort, o.limits.effort, "standard");
        fillSelect(els.director, o.directors);
        fillSelect(els.language, o.limits.dialogue_languages, "English");
        restoreFields();
      }
      renderTray();
    }).catch(function () {});
  }

  // ---- keep the work across a page refresh ----
  // Text, settings, the brief (with edited window prompts) and a running
  // render's job id. Files can't be kept here: re-add the pictures after a refresh.

  var STORE = "enhancedh3NG.state";
  var FIELDS = ["intent", "seconds", "shots", "aspect", "creativity", "director", "effort", "seed",
    "line", "speaker", "language", "delivery", "quality"];
  var saved = null;
  var renderJob = null;
  var briefNeedsFirstFrame = false;
  var saveTimer = null;

  function loadSaved() {
    try { saved = JSON.parse(localStorage.getItem(STORE) || "null"); } catch (e) { saved = null; }
  }

  function saveNow() {
    var state = { fields: {}, silent: els.silent.checked, cont: els.cont.checked, improv: els.improv.checked, speed: els.speed.value,
      keepfaces: !!(els.keepfaces && els.keepfaces.checked), lowmem: !!(els.lowmem && els.lowmem.checked),
      brief: lastBrief, needsFirstFrame: briefNeedsFirstFrame, job: renderJob,
      lastDone: lastDone, extendFrom: extendFrom };
    FIELDS.forEach(function (k) { state.fields[k] = els[k].value; });
    if (lastBrief && lastBrief.windows) {
      state.prompts = [].map.call(els.windows.querySelectorAll("textarea"), function (ta) { return ta.value; });
    }
    try { localStorage.setItem(STORE, JSON.stringify(state)); } catch (e) { /* private window or full */ }
  }

  function saveSoon() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(saveNow, 400);
  }

  function restoreFields() {
    if (!saved) return;
    FIELDS.forEach(function (k) {
      var v = saved.fields && saved.fields[k];
      if (v !== undefined && v !== null) els[k].value = v;
    });
    els.silent.checked = !!saved.silent;
    if (saved.cont !== undefined) els.cont.checked = !!saved.cont;
    if (saved.improv !== undefined) els.improv.checked = !!saved.improv;
    if (els.keepfaces && saved.keepfaces !== undefined) els.keepfaces.checked = !!saved.keepfaces;
    if (els.lowmem && saved.lowmem !== undefined && !els.lowmem.disabled) els.lowmem.checked = !!saved.lowmem;
    syncKeepFaces();
    // older saves had a Fast checkbox: ticked was Fast, unticked was the full 16 steps
    var sp = saved.speed || (saved.fast === undefined ? null : saved.fast ? "fast" : "full");
    if (sp) els.speed.value = sp;
  }

  function restoreBrief() {
    if (!saved || !saved.brief) return;
    briefNeedsFirstFrame = !!saved.needsFirstFrame;
    showBrief(saved.brief);
    var boxes = els.windows.querySelectorAll("textarea");
    (saved.prompts || []).forEach(function (text, i) { if (boxes[i]) boxes[i].value = text; });
    setMsg("Restored your last brief. Re-add any pictures before rendering.");
  }

  // ---- media tray ----

  function addFiles(kind, files) {
    Array.prototype.forEach.call(files, function (f) {
      if (f.type.indexOf(ACCEPT[kind]) !== 0) return;
      if (items[kind].length >= limit(kind)) return;
      // With a clip in the tray the first picture is the person to swap in, not a start frame.
      var defaultRole = kind === "image" ? (items.image.length || items.video.length ? "subject" : "frame_anchor_first")
        : kind === "video" ? "subject" : "bgm";
      items[kind].push({ file: f, url: URL.createObjectURL(f), role: defaultRole, note: "",
        auto: kind === "image" && defaultRole === "frame_anchor_first" });
      if (kind === "video") items.image.forEach(function (it) {
        if (it.auto && it.role === "frame_anchor_first") it.role = "subject";  // still the role picked for it, not yours
      });
    });
    renderTray();
  }

  function kindOf(file) {
    return ["image", "video", "audio"].filter(function (k) { return file.type.indexOf(ACCEPT[k]) === 0; })[0];
  }

  function renderTray() {
    ["image", "video", "audio"].forEach(function (kind) {
      var group = els.tray.querySelector('.ng-eh3-group[data-kind="' + kind + '"]');
      group.querySelector(".ng-eh3-count").textContent = "(" + items[kind].length + "/" + limit(kind) + ")";
      var box = group.querySelector(".ng-eh3-items");
      box.textContent = "";
      var roles = (options && options.roles && options.roles[kind]) || [];
      items[kind].forEach(function (it, i) {
        var row = document.createElement("div");
        row.className = "ng-eh3-item";
        var thumb = document.createElement(kind === "image" ? "img" : kind);
        thumb.src = it.url;
        if (kind !== "image") thumb.controls = kind === "audio";
        row.appendChild(thumb);
        var fields = document.createElement("div");
        fields.className = "ng-eh3-fields";
        var sel = document.createElement("select");
        sel.className = "ng-gen-input";
        roles.forEach(function (r) {
          var o = document.createElement("option");
          o.value = r; o.textContent = LABEL[kind] + " " + (i + 1) + ": " + r.replace(/_/g, " ");
          sel.appendChild(o);
        });
        sel.value = it.role;
        sel.onchange = function () { it.role = sel.value; it.auto = false; updateRefNote(); };
        var at = null;
        if (kind === "image") {
          at = document.createElement("input");
          at.type = "text"; at.className = "ng-gen-input"; at.placeholder = "keyframe at, e.g. 2.5s (optional)";
          at.value = it.at || "";
          at.oninput = function () { it.at = at.value.trim(); updateRefNote(); };
        }
        var note = document.createElement("input");
        note.type = "text"; note.className = "ng-gen-input"; note.placeholder = "note (optional)";
        note.value = it.note;
        note.oninput = function () { it.note = note.value; };
        fields.appendChild(sel); fields.appendChild(note);
        if (at) fields.appendChild(at);
        if (kind !== "audio") fields.appendChild(refRoleSelect(kind, it));
        if (kind !== "audio" && !it.asset) fields.appendChild(saveToLibraryRow(kind, it));
        row.appendChild(fields);
        var rm = document.createElement("button");
        rm.type = "button"; rm.className = "ng-gen-btn"; rm.style.width = "auto"; rm.textContent = "×";
        rm.onclick = function () { URL.revokeObjectURL(it.url); items[kind].splice(i, 1); renderTray(); };
        row.appendChild(rm);
        box.appendChild(row);
      });
    });
    updateRefNote();
  }

  // "Save to library": the tray item becomes a named asset (global, shared by every project), keeping the
  // base role chosen for it ("character 2" saves as "character"; the number is picked per render).
  function saveToLibraryRow(kind, it) {
    var row = document.createElement("div");
    row.style.cssText = "display: flex; gap: 6px; align-items: center";
    var name = document.createElement("input");
    name.type = "text"; name.className = "ng-gen-input"; name.placeholder = "save to library as... (letters, digits, - _)";
    name.style.flex = "1 1 auto";
    var btn = document.createElement("button");
    btn.type = "button"; btn.className = "ng-gen-btn"; btn.style.width = "auto"; btn.textContent = "Save to library";
    btn.onclick = function () {
      var fd = new FormData();
      fd.append("name", name.value.trim());
      fd.append("role", (it.refRole || "").split(" ")[0]);
      fd.append("file", it.file, it.file.name);
      btn.disabled = true;
      fetch("/api/ng/h3/ref-assets", { method: "POST", body: fd }).then(function (r) {
        return r.json().then(function (b) { return { ok: r.ok, body: b }; });
      }).then(function (r) {
        btn.disabled = false;
        if (!r.ok) { setMsg(r.body.error || "could not save the asset"); return; }
        it.asset = r.body.name; it.assetRole = r.body.role || ""; it.pack = false;
        setMsg("Saved " + r.body.name + " to the library. Make its pack on the RefPacks page to skip the encode.");
        loadAssets(); renderTray();
      }).catch(function (e) { btn.disabled = false; setMsg(e.message); });
    };
    row.appendChild(name); row.appendChild(btn);
    return row;
  }

  // What a reference IS for the Ref2VA render (h3_ref_rolesNG.py): the same role and number on several
  // pictures is one subject. The prompt may then say <Character 1>, <Outfit 1>...; the server writes
  // MiniMax's six-section reference prompt. Motion only takes a clip.
  var REF_ROLES = ["character", "item", "outfit", "location", "style", "motion"];
  var REF_ROLE_COUNT = { character: 3, item: 3, outfit: 2, location: 1, style: 1, motion: 3 };

  function refRoleSelect(kind, it) {
    var sel = document.createElement("select");
    sel.className = "ng-gen-input";
    sel.title = "What this reference is. Pictures with the same role and number are one subject; "
      + "write <Character 1>, <Outfit 1>... in your text to name them.";
    var none = document.createElement("option");
    none.value = ""; none.textContent = "Reference role: none";
    sel.appendChild(none);
    REF_ROLES.forEach(function (role) {
      if (role === "motion" && kind !== "video") return;
      for (var n = 1; n <= REF_ROLE_COUNT[role]; n++) {
        var o = document.createElement("option");
        o.value = role + " " + n;
        o.textContent = "As <" + role.charAt(0).toUpperCase() + role.slice(1) + " " + n + ">";
        sel.appendChild(o);
      }
    });
    sel.value = it.refRole || "";
    sel.onchange = function () { it.refRole = sel.value; updateRefNote(); };
    return sel;
  }

  function refRolesSet(refs) {
    return refs.some(function (it) { return !!it.refRole || !!it.assetRole; });
  }

  // Pictures that are not a first, last or timed frame, then the clips, are references for the
  // renderer (the Ref2VA model): <Picture N> and <Video N> number within their own kind, in tray order.
  function referenceItems() {
    var pictures = items.image.filter(function (it) { return it.role !== "frame_anchor_first" && it.role !== "frame_anchor_last" && !it.at; });
    return pictures.concat(items.video);
  }

  // The Clean (hybrid) look is the default whenever references are in the tray (measured: same memory and time as
  // Standard, less banding, calmer motion); a choice made in the dropdown is kept.
  var hybridTouched = false;
  function syncHybridDefault(refCount) {
    if (!els.hybrid || hybridTouched || els.hybrid.disabled) return;
    var want = refCount > 0 && !keepFaces() ? "45-49" : "";
    if (els.hybrid.value !== want) els.hybrid.value = want;
  }

  function updateRefNote() {
    var refs = referenceItems().length;
    syncHybridDefault(refs);
    if (keepFaces()) {
      els.refnote.textContent = refs
        ? "Pictures here are kept in every window of the clip (the first-frame model, up to 3). They are not sent to the brief writer, so describe the people in your text. Clips are not supported in this mode."
        : (items.audio.length ? "Sound files only shape the brief's wording for now." : "");
      return;
    }
    var frames = items.image.length - items.image.filter(function (it) { return it.role !== "frame_anchor_first" && it.role !== "frame_anchor_last" && !it.at; }).length;
    els.refnote.textContent = refs
      ? (frames ? "Pictures and clips here are rendered as references, which cannot be mixed with first, last or timed frames: change those pictures' role, or remove them."
        : "Pictures and clips here are rendered as references (the Ref2VA model, one 5 s window). Sound is not used yet."
          + (refRolesSet(referenceItems())
            ? " With reference roles set, the prompt is sent in MiniMax's reference format; your text may name them as <Character 1>, <Outfit 1> and so on."
            : ""))
      : (items.audio.length ? "Sound files only shape the brief's wording for now." : "");
  }

  // ---- the global reference library (h3_ref_assetsNG.py): an asset joins the tray as an ordinary file, with
  // its role and, when it has a usable pack, the pack name; the render sends the packs if every reference has one.
  var libraryAssets = [];
  var EXT_OF = { "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "video/mp4": ".mp4",
    "video/quicktime": ".mov", "video/webm": ".webm" };

  var libraryBundles = [];

  function loadAssets() {
    if (!els.assetpick) return;
    var bundlesP = fetch("/api/ng/h3/ref-bundles").then(function (r) { return r.json(); })
      .then(function (j) { return j.bundles || []; }).catch(function () { return []; });
    fetch("/api/ng/h3/ref-assets").then(function (r) { return r.json(); }).then(function (j) {
      return bundlesP.then(function (bundles) { return { assets: j.assets || [], bundles: bundles }; });
    }).then(function (j) {
      libraryAssets = j.assets.filter(function (a) { return a.ok; });
      libraryBundles = j.bundles.filter(function (b) { return b.ok; });
      var keep = els.assetpick.value;
      els.assetpick.textContent = "";
      var first = document.createElement("option");
      first.value = ""; first.textContent = libraryAssets.length ? "Library: pick an asset" : "Library: no assets yet";
      els.assetpick.appendChild(first);
      libraryAssets.forEach(function (a) {
        var o = document.createElement("option");
        o.value = a.name;
        o.textContent = a.name + " (" + a.kind + (a.role ? ", " + a.role : "") + (a.pack && a.pack.ok ? ", pack" : "") + ")";
        els.assetpick.appendChild(o);
      });
      if (libraryBundles.length) {
        var grp = document.createElement("optgroup");
        grp.label = "Bundles";
        libraryBundles.forEach(function (b) {
          var o = document.createElement("option");
          o.value = "bundle:" + b.name;
          o.textContent = b.name + " (bundle, " + b.assets.length + " assets)";
          grp.appendChild(o);
        });
        els.assetpick.appendChild(grp);
      }
      els.assetpick.value = keep;
    }).catch(function () {});
  }

  // One asset into the tray. Resolves to "" when added, or a sentence saying why not (never rejects), so a
  // bundle can add its assets one after another and report what it skipped.
  function addOneAsset(name) {
    var a = libraryAssets.filter(function (x) { return x.name === name; })[0];
    if (!a) return Promise.resolve(name + " is not in the library any more.");
    var kind = a.kind;
    if (items[kind].length >= limit(kind)) return Promise.resolve("The tray is full for " + (kind === "image" ? "pictures" : "clips") + " (" + name + " not added).");
    if (items[kind].some(function (it) { return it.asset === name; })) return Promise.resolve(name + " is already in the tray.");
    return fetch("/api/ng/h3/ref-assets/" + encodeURIComponent(name) + "/file").then(function (r) {
      if (!r.ok) throw new Error("could not read " + name + " from the library");
      return r.blob();
    }).then(function (blob) {
      var file = new File([blob], name + (EXT_OF[blob.type] || (kind === "video" ? ".mp4" : ".png")), { type: blob.type });
      var role = kind === "image" ? (items.image.length || items.video.length ? "subject" : "frame_anchor_first") : "subject";
      items[kind].push({ file: file, url: URL.createObjectURL(file), role: role, note: "", auto: false,
        asset: name, assetRole: a.role || "", pack: !!(a.pack && a.pack.ok) });
      // A reference from the library is a reference, not a start frame.
      if (kind === "image") items.image[items.image.length - 1].role = "subject";
      renderTray();
      return "";
    }).catch(function (e) { return e.message; });
  }

  var adding = false;  // one library add at a time: a second click while one is running is not silently lost
  function addAsset() {
    var value = els.assetpick.value;
    if (!value) { setMsg("Pick an asset or bundle from the library first."); return; }
    if (adding) { setMsg("Still adding the last pick - click again in a moment."); return; }
    var names;
    if (value.indexOf("bundle:") === 0) {
      var b = libraryBundles.filter(function (x) { return "bundle:" + x.name === value; })[0];
      if (!b) { setMsg("That bundle is not in the library any more."); return; }
      names = b.assets.slice();
    } else {
      names = [value];
    }
    adding = true; setMsg("");
    var notes = [];
    names.reduce(function (chain, n) {
      return chain.then(function () { return addOneAsset(n).then(function (m) { if (m) notes.push(m); }); });
    }, Promise.resolve()).then(function () {
      adding = false;
      setMsg(notes.join(" "));
    });
  }

  // The role for each reference when the user set none: an asset's own role, numbered per render
  // ("character 1", "character 2", "outfit 1"). A role set in the tray wins.
  function effectiveRefRoles(refs) {
    var seen = {};
    return refs.map(function (it) {
      if (it.refRole) return it.refRole;
      if (!it.assetRole) return "";
      seen[it.assetRole] = (seen[it.assetRole] || 0) + 1;
      return it.assetRole + " " + seen[it.assetRole];
    });
  }

  function wireTray() {
    ["image", "video", "audio"].forEach(function (kind) {
      var group = els.tray.querySelector('.ng-eh3-group[data-kind="' + kind + '"]');
      var drop = group.querySelector(".ng-eh3-drop");
      group.querySelector(".ng-eh3-add").onclick = function () {
        els.file.accept = kind + "/*";
        els.file.onchange = function () { addFiles(kind, els.file.files); els.file.value = ""; };
        els.file.click();
      };
      drop.ondragover = function (e) { e.preventDefault(); drop.classList.add("over"); };
      drop.ondragleave = function () { drop.classList.remove("over"); };
      drop.ondrop = function (e) {
        e.preventDefault(); drop.classList.remove("over");
        addFiles(kind, e.dataTransfer.files);
      };
    });
    // Paste anywhere in the view (not inside a text box that wants text).
    document.addEventListener("paste", function (e) {
      if (!els.main || els.main.style.display === "none") return;
      var files = e.clipboardData ? e.clipboardData.files : [];
      if (!files.length) return;
      Array.prototype.forEach.call(files, function (f) {
        var kind = kindOf(f);
        if (kind) addFiles(kind, [f]);
      });
      e.preventDefault();
    });
  }

  // ---- brief ----

  function dialogue() {
    var text = els.line.value.trim();
    if (!text || els.delivery.value === "sung") return null;
    return [{ text: text, language: els.language.value || "English", speaker: els.speaker.value.trim() || undefined }];
  }

  function writeBrief() {
    if (busy) return;
    var intent = els.intent.value.trim();
    if (!intent) { setMsg("Describe what happens first."); els.intent.focus(); return; }
    var line = els.line.value.trim();
    if (line && els.delivery.value === "sung") {
      intent += ' The ' + (els.speaker.value.trim() || "character") + ' sings: "' + line + '".';
    }

    var form = new FormData();
    form.append("intent", intent);
    // A reference render is one 5 s window (chained windows carry no references yet).
    var seconds = parseFloat(els.seconds.value) || 10;
    capNote = "";
    if (!extendFrom && !keepFaces() && referenceItems().length && seconds > REF_MAX_SECONDS) {
      seconds = REF_MAX_SECONDS;
      els.seconds.value = String(seconds);
      capNote = " Seconds was set to " + seconds + ": references render one 5 s window.";
    }
    form.append("seconds", String(seconds));
    ["shots", "aspect", "creativity", "director", "effort", "seed"].forEach(function (k) {
      if (els[k].value) form.append(k, els[k].value);
    });
    if (els.silent.checked) form.append("silent", "true");
    if (els.cont.checked) form.append("continue_windows", "true");
    if (extendFrom) form.append("extend_job", extendFrom);   // the brief writer cannot see the clip: the server reads its cast and look
    if (els.improv.checked) form.append("improvise", "true");
    var d = dialogue();
    if (d) {
      form.append("dialogue", JSON.stringify(d));
    }
    briefNeedsFirstFrame = !extendFrom && items.image.some(function (it) { return it.role === "frame_anchor_first"; });
    var assets = [], n = 0;
    // An extension is written as plain text: the earlier clip goes to the renderer
    // only, and a tray picture would add a <Picture 1> header the extend path lacks.
    ["image", "video", "audio"].forEach(function (kind) {
      if (extendFrom) return;
      items[kind].forEach(function (it) {
        // Kept pictures go to the renderer only: a brief written from reference pictures comes out in the
        // one-window reference layout, which cannot be cut into windows. The first-frame picture still goes.
        if (keepFaces() && ((kind === "image" && !isFrameItem(it)) || kind === "video")) return;
        var field = "f" + n++;
        form.append(field, it.file, it.file.name);
        assets.push({ field: field, kind: kind, role: it.role, note: it.note || undefined });
      });
    });
    if (assets.length) form.append("assets", JSON.stringify(assets));

    run("Writing the brief (this can take a minute)...", fetch(API + "/brief", { method: "POST", body: form }));
  }

  function writeWithWriter() {
    if (busy) return;
    var intent = els.intent.value.trim();
    if (!intent) { setMsg("Describe what happens first."); els.intent.focus(); return; }
    var form = new FormData();
    form.append("intent", intent);
    form.append("seconds", els.seconds.value || "5.1");
    if (els.speaker.value.trim()) form.append("speaker", els.speaker.value.trim());
    if (extendFrom) { form.append("extend_job", extendFrom); form.append("look", "true"); }   // Gemma looks at the last frame for the blind writer
    briefNeedsFirstFrame = !extendFrom && items.image.some(function (it) { return it.role === "frame_anchor_first"; });
    capNote = "";
    run("The H3 writer is writing one window (about " + (extendFrom ? "40" : "20") + " s)...", fetch(API + "/write-window", { method: "POST", body: form }));
  }

  function refine() {
    var change = els.change.value.trim();
    if (!lastBrief || !change || busy) return;
    if (!lastBrief.id) { setMsg("Rewrite works on a compiler brief. Edit the window text by hand, or write the brief again."); return; }
    run("Rewriting...", fetch(API + "/refine", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: lastBrief.id, change: change, seconds: parseFloat(els.seconds.value) || 10 }),
    }));
  }

  function run(msg, request) {
    busy = true; els.write.disabled = true; els.writer.disabled = true; els.refine.disabled = true;
    setMsg(msg);
    request.then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); })
      .then(function (r) {
        if (!r.ok) { setMsg(r.body.error || "Failed."); return; }
        showBrief(r.body);
        setMsg(r.body.windows ? "Brief ready: " + r.body.windows.length + " window(s). Edit below, then Render." + (r.body.note ? " " + r.body.note : "") + capNote : "");
        els.result.scrollIntoView({ behavior: "smooth", block: "start" });
        saveNow();
      })
      .catch(function (e) { setMsg(e.message); })
      .then(function () { busy = false; els.write.disabled = false; els.writer.disabled = false; els.refine.disabled = false; });
  }

  function showBrief(b) {
    lastBrief = b;
    if (b.status && b.status !== "ready" && b.question) {
      els.result.style.display = "";
      els.summary.textContent = "The compiler asks: " + b.question +
        (b.default_if_unanswered ? " (default: " + b.default_if_unanswered + ")" : "");
      els.diag.textContent = ""; els.windows.textContent = "";
      return;
    }
    els.result.style.display = "";
    var t = b.target || {};
    els.summary.textContent = (b.mode || "") + " · " + (t.effective_seconds || "?") + " s · " +
      (b.windows || []).length + " window(s) · " + (b.prompt_tokens || "?") + " tokens";
    els.diag.textContent = "";
    (b.diagnostics || []).forEach(function (d) {
      var p = document.createElement("div");
      p.className = "ng-eh3-warn";
      p.textContent = typeof d === "string" ? d : (d.severity ? d.severity + ": " : "") + (d.message || JSON.stringify(d));
      els.diag.appendChild(p);
    });
    els.windows.textContent = "";
    (b.windows || []).forEach(function (w, i) {
      var box = document.createElement("div");
      box.className = "ng-eh3-window";
      var label = document.createElement("label");
      label.className = "ng-gen-label";
      label.textContent = "Window " + (i + 1) + (w.generated ? " (written by Gemma to carry on)" : w.continues ? " (carries on the previous shot)" : " (shot " + w.shots.join(", ") + ")");
      var ta = document.createElement("textarea");
      ta.className = "ng-gen-input";
      ta.value = w.prompt;
      ta.dataset.window = String(i);
      box.appendChild(label); box.appendChild(ta);
      els.windows.appendChild(box);
    });
  }

  // ---- render ----

  var pollTimer = null;
  var REF_MAX_SECONDS = 5.167;
  // "Keep the reference pictures in every window": the first-frame model with the runner's --reference, any length.
  function keepFaces() { return !!(els.keepfaces && els.keepfaces.checked); }
  // The look selector belongs to the one-window Ref2VA route; with kept pictures it would do nothing, so it is switched off.
  function syncKeepFaces() {
    if (!els.hybrid) return;
    var on = !!(els.keepfaces && els.keepfaces.checked);
    els.hybrid.disabled = on;
    els.hybrid.title = on ? "Not used while the reference pictures are kept in every window (that route uses the first-frame model)." : "";
  }
  function isFrameItem(it) { return it.role === "frame_anchor_first" || it.role === "frame_anchor_last" || !!it.at; }
  var capNote = "";  // set when Write brief shortened Seconds for a reference render

  function setRender(text) { els.renderstatus.textContent = text || ""; }

  // Upscale 2x: a queued task on the finished film (LTX's upscaler adapter, a few minutes per 5 s).
  // Sharp 2x: the same kind of queued task (PiperSR on the Neural Engine, seconds, keeps the picture as it is).
  function startSizeUp(kind) {
    if (!lastDone) return;
    var sharp = kind === "sharp";
    els.upscale.disabled = true;
    if (els.sharp) els.sharp.disabled = true;
    setRender(sharp ? "Starting the 2x sharpen..." : "Starting the 2x upscale...");
    function back() { els.upscale.disabled = false; if (els.sharp) els.sharp.disabled = false; }
    fetch("/api/ng/h3/jobs/" + lastDone + "/" + kind, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" })
      .then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); })
      .then(function (r) {
        back();
        if (!r.ok || !r.body.job_id) { setRender(r.body.error || (sharp ? "Could not start the sharpen." : "Could not start the upscale.")); return; }
        els.render.disabled = true;
        renderJob = r.body.job_id;
        saveNow();
        pollJob(r.body.job_id);
      })
      .catch(function (e) { back(); setRender(e.message); });
  }
  function startUpscale() { startSizeUp("upscale"); }
  function startSharp() { startSizeUp("sharp"); }

  // Soft finish: the colour pass (finish_jobsNG: softer contrast, filmic roll-off, lifted shadows) on the finished film.
  // The finish route takes the H3 job id; its own job is polled here, and the finished copy plays beside the original.
  function startFinish() {
    if (!lastDone) return;
    els.finish.disabled = true;
    setRender("Starting the soft finish...");
    var form = new FormData();
    form.append("h3_job_id", lastDone);
    fetch("/api/ng/finish/jobs", { method: "POST", body: form })
      .then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); })
      .then(function (r) {
        if (!r.ok || !r.body.job_id) { els.finish.disabled = false; setRender(r.body.error || "Could not start the soft finish."); return; }
        pollFinish(r.body.job_id, Date.now());
      })
      .catch(function (e) { els.finish.disabled = false; setRender(e.message); });
  }

  function pollFinish(id, started) {
    var timer = setInterval(function () {
      fetch("/api/ng/finish/jobs/" + id).then(function (r) { return r.json(); }).then(function (j) {
        if (j.status === "completed") {
          clearInterval(timer);
          els.finish.disabled = false;
          setRender("Done: soft finish (the original is kept). Download: " + j.download_url);
          els.video.src = j.video_url + "?v=" + Date.now();
          els.video.style.display = "";
        } else if (j.status === "failed" || j.cancelled) {
          clearInterval(timer);
          els.finish.disabled = false;
          setRender("The soft finish failed: " + (j.error || "stopped"));
        } else {
          var up = Math.round((Date.now() - started) / 1000);
          setRender("Soft finish \u00b7 " + Math.floor(up / 60) + ":" + ("0" + (up % 60)).slice(-2) + " elapsed");
        }
      }).catch(function (e) { clearInterval(timer); els.finish.disabled = false; setRender(e.message); });
    }, 2000);
  }

  function loadFinish() {
    fetch("/api/ng/finish/status").then(function (r) { return r.json(); }).then(function (h) {
      if (!els.finish) return;
      els.finish.dataset.ok = h.ok ? "1" : "";
      if (!h.ok) { els.finish.disabled = true; els.finish.title = "Soft finish is not available: " + (h.problems || []).join("; "); }
    }).catch(function () { /* the button simply stays as it is */ });
  }

  function updateExtend() {
    if (els.finish) els.finish.style.display = lastDone ? "" : "none";
    if (els.upscale) els.upscale.style.display = lastDone ? "" : "none";
    if (els.sharp) els.sharp.style.display = lastDone ? "" : "none";
    els.extend.style.display = lastDone || extendFrom ? "" : "none";
    els.extend.textContent = extendFrom ? "Stop extending" : "Extend this video";
    els.extendnote.textContent = extendFrom
      ? "Extending the last render. Describe the same people and place and what happens next; Seconds is the time to add. " +
        (keepFaces() ? "Pictures in the tray with a subject-style role are kept in every new window." : "Tray items are ignored.")
      : "";
  }

  function toggleExtend() {
    extendFrom = extendFrom ? null : lastDone;
    updateExtend();
    saveNow();
  }

  function render() {
    if (!lastBrief || !lastBrief.windows) return;
    var prompts = [].map.call(els.windows.querySelectorAll("textarea"), function (ta) { return ta.value.trim(); });
    if (prompts.some(function (p) { return !p; })) { setRender("A window prompt is empty."); return; }
    var form = new FormData();
    var seconds = (lastBrief.target && lastBrief.target.effective_seconds) || parseFloat(els.seconds.value) || 5;
    form.append("duration_s", String(seconds));
    if (prompts.length > 1) form.append("chain_prompts", JSON.stringify(prompts));
    else form.append("prompt", prompts[0]);
    form.append("quality", els.quality.value);
    if (els.speed.value === "fast") form.append("tristep", "true");
    else if (els.speed.value === "flex") form.append("flex", "true");
    if (els.seed.value) form.append("seed", els.seed.value);
    if (els.lowmem && els.lowmem.checked) form.append("low_memory", "true");
    var first = extendFrom ? null : items.image.filter(function (it) { return it.role === "frame_anchor_first"; })[0];
    if (!first && briefNeedsFirstFrame) {
      setRender("This brief used a first-frame picture. Add it again (role: frame anchor first), or it would render as text-only.");
      return;
    }
    if (first) form.append("file", first.file, first.file.name);
    var last = items.image.filter(function (it) { return it.role === "frame_anchor_last"; })[0];
    if (last) form.append("last_file", last.file, last.file.name);
    if (!extendFrom) items.image.filter(function (it) { return it.at; }).forEach(function (it) {
      form.append("keyframe_files", it.file, it.file.name);
      form.append("keyframe_times", it.at);
    });

    // An extension carries the kept pictures too (every extension window starts from the carried frame, so they come
    // after it); without the box ticked, tray items are ignored when extending, as before.
    var refs = (extendFrom && !keepFaces()) ? [] : referenceItems();
    var faces = keepFaces() && refs.length > 0;
    if (faces) {
      if (items.video.length) { setRender("Only pictures can be kept in every window. Remove the clip, or untick the box."); return; }
      if (refs.length > 3) { setRender("At most 3 pictures can be kept in every window (got " + refs.length + ")."); return; }
      if (last || items.image.some(function (it) { return it.at; })) {
        setRender("Pictures kept in every window combine with a first frame, not a last or timed frame. Change those pictures' role, or remove them.");
        return;
      }
      if (refmodOn()) { setRender("Pictures kept in every window do not combine with a RefMod: untick one of them."); return; }
    }
    if (els.speed.value === "flex" && !((refs.length && !faces) ? flexOk.ref : flexOk.plain)) {
      setRender(refs.length ? "Flex with reference pictures needs the Ref2VA Flex adapter, which is not built here. Pick Fast." : "Flex is not available here. Pick Fast or Full.");
      return;
    }
    var refmods = refmodOn() && refmodUi ? refmodUi.selected() : [];
    if (refmodOn() && !refmods.length) { setRender("Pick a RefMod, or untick \"Use a RefMod\"."); return; }
    if (refmods.length) {
      var why = extendFrom ? "A RefMod cannot be used to extend a clip."
        : prompts.length > 1 ? "A RefMod renders one 5 s window, but this brief has " + prompts.length + ". Make the clip shorter (5 s or less)."
        : (first || last || items.image.some(function (it) { return it.at; })) ? "A RefMod cannot be mixed with a first, last or timed frame picture. Change those pictures' role or remove them."
        : refs.length ? "A RefMod cannot be mixed with reference pictures from the tray. Remove them, or untick \"Use a RefMod\"."
        : "";
      if (why) { setRender(why); return; }
      form.append("refmods", JSON.stringify(refmods));
      form.append("model", "h3ref");
    }
    if (faces) {
      refs.forEach(function (it) { form.append("reference_files", it.file, it.file.name); });
      form.append("reference_mode", "faces");   // the first-frame model: no model field, no hybrid
    } else if (refs.length) {
      if (first || last || items.image.some(function (it) { return it.at; })) {
        setRender("References cannot be mixed with a first, last or timed frame picture. Change the role of those pictures (the portrait to be swapped in should be a subject), or remove them.");
        return;
      }
      var usePacks = !!(els.usepacks && els.usepacks.checked) && refs.every(function (it) { return it.asset && it.pack; });
      if (usePacks) refs.forEach(function (it) { form.append("reference_packs", it.asset); });
      else refs.forEach(function (it) { form.append("reference_files", it.file, it.file.name); });
      // One role per file, in the same order, only when any is set (none = exactly the old render).
      if (refRolesSet(refs)) effectiveRefRoles(refs).forEach(function (r) { form.append("reference_roles", r); });
      form.append("model", "h3ref");
      if (els.hybrid && els.hybrid.value) form.append("adaln_blocks", els.hybrid.value);
    }

    if (els.hybrid && els.hybrid.value && !refs.length) {
      setRender("The cleaner look applies to reference-picture renders. Add a reference picture, or set the look back to Standard.");
      return;
    }

    els.render.disabled = true;
    els.video.style.display = "none";
    if (window.EnhancedH3RerollNG) window.EnhancedH3RerollNG.hide();
    setRender("Submitting...");
    var source = extendFrom
      ? fetch("/api/ng/h3/jobs/" + extendFrom + "/video").then(function (r) {
        if (!r.ok) throw new Error("The clip to extend is no longer on the server.");
        return r.blob();
      }).then(function (blob) { form.append("extend_file", blob, "extend.mp4"); })
      : Promise.resolve();
    source.then(function () { return fetch("/api/ng/h3/generate", { method: "POST", body: form }); })
      .then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); })
      .then(function (r) {
        if (!r.ok || !r.body.job_id) { setRender(r.body.error || "Could not start the render."); els.render.disabled = false; return; }
        renderJob = r.body.job_id;
        saveNow();
        pollJob(r.body.job_id);
      })
      .catch(function (e) { setRender(e.message); els.render.disabled = false; });
  }

  // Where a running job is, from the runner's log lines: the current window
  // (it prints "### window k/n ###" from window 2 on), stage and denoise step.
  var STAGES = [["text_encode", 0.00, "encoding the prompt"], ["keyframe_encode", 0.12, "encoding the start frame"],
    ["dit_load", 0.14, "loading the model"], ["joint_denoise", 0.20, "denoising"],
    ["video_vae_decode", 0.90, "decoding the video"], ["audio_vae_decode", 0.98, "decoding the sound"]];

  function progressOf(job) {
    var log = job.log_tail || [];
    if (job.task === "upscale" || job.task === "sharp") {
      var up = Date.now() / 1000 - (job.dispatched_at || Date.now() / 1000);
      var est = (job.meta && job.meta.estimate_min) || 0;
      return { frac: est ? Math.min(0.95, up / 60 / est) : 0.1,
        text: (job.task === "sharp" ? "Sharpening 2x \u00b7 " : "Upscaling 2x \u00b7 ") + Math.floor(up / 60) + ":" + ("0" + Math.floor(up % 60)).slice(-2) + " elapsed" +
          (est ? " (about " + est + " min in all)" : "") };
    }
    var windows = (lastBrief && lastBrief.windows && lastBrief.windows.length) || 1;
    var start = 0, win = 1;
    if (job.reroll) windows = 1;  // a re-roll renders one window
    log.forEach(function (line, i) {
      var m = /### window (\d+)\/(\d+) ###/.exec(line);
      if (m) { start = i; win = parseInt(m[1], 10); windows = parseInt(m[2], 10); }
    });
    var stage = null, step = null;
    log.slice(start).forEach(function (line) {
      var m = /== w\d+_(\w+?) ==/.exec(line);
      if (m) { stage = m[1].replace(/_q8$/, ""); step = null; }
      var s2 = /step (\d+)\/(\d+):/.exec(line);
      if (s2) step = [parseInt(s2[1], 10), parseInt(s2[2], 10)];
    });
    var inWindow = 0, what = "starting";
    STAGES.forEach(function (st) {
      if (stage && stage.indexOf(st[0]) === 0) { inWindow = st[1]; what = st[2]; }
    });
    if (stage && stage.indexOf("joint_denoise") === 0 && step) inWindow = 0.20 + 0.70 * (step[0] / step[1]);
    var frac = Math.min(0.99, (win - 1 + inWindow) / windows);
    var elapsed = job.dispatched_at ? Date.now() / 1000 - job.dispatched_at : 0;
    var text = "Window " + win + " of " + windows + " · " + what +
      (step ? ", step " + step[0] + " of " + step[1] : "");
    if (elapsed) {
      text += " · " + Math.floor(elapsed / 60) + ":" + ("0" + Math.floor(elapsed % 60)).slice(-2) + " elapsed";
      if (frac > 0.15) text += " · about " + Math.max(1, Math.round(elapsed * (1 - frac) / frac / 60)) + " min left";
    }
    return { frac: frac, text: text };
  }

  // Stop the render in progress (a queued one is dropped, a rendering one has its process killed).
  function stopRender() {
    if (!renderJob) return;
    els.stop.disabled = true;
    setRender("Stopping...");
    fetch("/api/ng/h3/jobs/" + renderJob, { method: "DELETE" }).catch(function () { els.stop.disabled = false; });
  }

  function pollJob(jobId) {
    clearInterval(pollTimer);
    els.stop.style.display = "";
    els.stop.disabled = false;
    var tick = function () {
      fetch("/api/ng/h3/jobs/" + jobId).then(function (r) { return r.json(); }).then(function (job) {
        if (!job.status) {
          clearInterval(pollTimer);
          els.stop.style.display = "none";
          renderJob = null; saveNow();
          setRender("That render is no longer on the server (it restarted?). Check the H3 view's job log.");
          els.render.disabled = false;
        } else if (job.status === "completed") {
          clearInterval(pollTimer);
          els.stop.style.display = "none";
          renderJob = null; saveNow();
          els.progress.style.display = "none";
          if (job.task === "upscale" || job.task === "sharp") {
            // The upscaled copy plays but does not replace the film: Extend and Reroll stay on the original.
            setRender((job.task === "sharp" ? "Done: 2x sharpen (PiperSR). Download: " : "Done: 2x upscale. Download: ") + job.video_url.replace("/video", "/download"));
            els.video.src = job.video_url + "?v=" + Date.now();
            els.video.style.display = "";
            els.render.disabled = false;
            return;
          }
          setRender("Done.");
          // A re-roll's film is the source job's latest version, not the one-window job's clip.
          var film = job.reroll ? job.reroll.source : jobId;
          lastDone = film; extendFrom = null; updateExtend(); saveNow();
          els.video.src = "/api/ng/h3/jobs/" + film + "/video?v=" + Date.now();
          els.video.style.display = "";
          if (window.EnhancedH3RerollNG) window.EnhancedH3RerollNG.show(film);
          els.render.disabled = false;
        } else if (job.status === "failed") {
          clearInterval(pollTimer);
          els.stop.style.display = "none";
          renderJob = null; saveNow();
          els.progress.style.display = "none";
          setRender(/cancelled/i.test(job.error || "") ? "Stopped." : "Failed: " + (job.error || "unknown error"));
          els.render.disabled = false;
        } else {
          if (job.status === "rendering") {
            var pr = progressOf(job);
            setRender(pr.text);
            els.progress.style.display = "";
            els.progress.value = Math.round(pr.frac * 100);
          } else {
            setRender(job.status || "queued");
          }
        }
      }).catch(function () {});
    };
    pollTimer = setInterval(tick, 3000);
    tick();
  }

  function init() {
    if (inited || !els.main) return;
    inited = true;
    els.write.onclick = writeBrief;
    els.writer.onclick = writeWithWriter;
    els.refine.onclick = refine;
    els.render.onclick = render;
    els.extend.onclick = toggleExtend;
    if (els.upscale) els.upscale.onclick = startUpscale;
    if (els.sharp) els.sharp.onclick = startSharp;
    if (els.finish) els.finish.onclick = startFinish;
    if (els.keepfaces) els.keepfaces.onchange = function () { syncKeepFaces(); updateRefNote(); updateExtend(); saveSoon(); };
    if (els.lowmem) els.lowmem.addEventListener("change", saveSoon);
    if (window.EnhancedH3RerollNG) window.EnhancedH3RerollNG.init(els.rerolls, {
      say: setRender,
      playUrl: function (url) { els.video.src = url; els.video.style.display = ""; els.video.play(); },
      startPolling: function (jobId) { renderJob = jobId; saveNow(); els.render.disabled = true; pollJob(jobId); }
    });
    loadSaved();
    restoreFields();
    restoreBrief();
    els.stop.addEventListener("click", stopRender);
    if (window.H3RefmodsNG) {
      refmodUi = window.H3RefmodsNG({ api: "/api/ng/h3", els: { model: refmodModel, refmodsBlock: els["refmod-block"],
        refmodsNote: els["refmod-note"], refmodsRows: els["refmod-rows"], refmodAdd: els["refmod-add"] } });
      els["refmod-on"].addEventListener("change", onRefmodToggle);
      els.speed.addEventListener("change", syncHybrid);
      els["refmod-add"].addEventListener("click", function () { if (refmodUi.hasRoom()) refmodUi.addRow(); });
    } else {
      els["refmod-on"].disabled = true;
    }
    els.main.addEventListener("input", saveSoon);
    els.main.addEventListener("change", saveSoon);
    if (saved && saved.job) {
      renderJob = saved.job;
      els.render.disabled = true;
      pollJob(saved.job);
    }
    if (saved) { lastDone = saved.lastDone || null; extendFrom = saved.extendFrom || null; }
    if (lastDone && window.EnhancedH3RerollNG) window.EnhancedH3RerollNG.show(lastDone);
    updateExtend();
    wireTray();
    if (els.assetadd) els.assetadd.onclick = addAsset;
    if (els.hybrid) els.hybrid.addEventListener("change", function () { hybridTouched = true; });
    if (els.assetpick) els.assetpick.addEventListener("mousedown", loadAssets);  // new assets show up without a reload
    loadAssets();
    loadOptions();
    renderTray();
  }

  // The H3 view can pop this workspace out into a window (static/h3EnhancedPopoutNG.js): while it is
  // out, the task switcher must not hide it.
  var popped = false;

  // The brief's per-window prompts as they are now (edits included), and its length in seconds.
  function windowsNow() {
    if (!lastBrief || !lastBrief.windows) return null;
    var prompts = [].map.call(els.windows.querySelectorAll("textarea"), function (ta) { return ta.value.trim(); }).filter(Boolean);
    if (!prompts.length) return null;
    return { prompts: prompts, seconds: (lastBrief.target && lastBrief.target.effective_seconds) || prompts.length * 5 };
  }

  function sync(active) {
    refreshEls();
    var on = !!(active && active.task === "enhancedh3");
    if (els.pane) els.pane.style.display = on ? "" : "none";
    if (els.main && !popped) els.main.style.display = on ? "" : "none";
    if (!on) return;
    var controls = document.getElementById("ng-controls-pane");
    if (controls) controls.style.display = "none";
    init();
  }

  window.EnhancedH3NG = {
    sync: sync,
    ensureInit: function () { refreshEls(); init(); },
    setPopped: function (v) { popped = !!v; },
    windows: windowsNow
  };
})();
