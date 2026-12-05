/**
 * refpacksNG.js -- "RefPacks" bottom-bar view: the global library of named reference assets (a picture or
 * clip with a role) and the pack (cached latent) made from each.
 *
 * Backend: routes/h3RefAssetsNG.py. Saving an asset uploads the file; "Make pack" queues a task job in the
 * H3 queue (POST .../<name>/pack -> job_id, polled at /api/ng/h3/jobs/<id>) and the list refreshes when it ends.
 *
 * window.RefPacksNG = { sync } -- sync(active) is called on every ProjectManager.render().
 */
(function () {
  "use strict";

  var API = "/api/ng/h3/ref-assets";
  var els = null, inited = false, loadedOnce = false;
  var working = {}; // asset name -> note while its pack job runs

  function $(id) { return document.getElementById(id); }
  function node(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function refreshEls() {
    els = {
      pane: $("ng-refpacks-pane"), main: $("ng-refpacks-main"), file: $("ng-rp-file"), name: $("ng-rp-name"),
      role: $("ng-rp-role"), save: $("ng-rp-save"), status: $("ng-rp-status"), count: $("ng-rp-count"),
      list: $("ng-rp-list"), bname: $("ng-rp-bundle-name"), bpick: $("ng-rp-bundle-pick"),
      bsave: $("ng-rp-bundle-save"), bstatus: $("ng-rp-bundle-status"), bhead: $("ng-rp-bundles-head"),
      blist: $("ng-rp-bundles"), ifile: $("ng-rp-import-file"), iimport: $("ng-rp-import"),
      istatus: $("ng-rp-import-status")
    };
  }
  function say(text) { if (els.status) els.status.textContent = text || ""; }
  function bsay(text) { if (els.bstatus) els.bstatus.textContent = text || ""; }
  function errText(r, j) { return (j && j.error) || ("request failed (" + r.status + ")"); }

  function packLine(a) {
    if (working[a.name]) return working[a.name];
    if (!a.pack) return "no pack yet";
    if (!a.pack.ok) return "pack unusable: " + a.pack.reason;
    var bits = [a.pack.width + "x" + a.pack.height];
    if (a.kind === "video") bits.push(a.pack.frames + " frames");
    bits.push(a.pack.size_mb + " MB");
    return "pack ready (" + bits.join(", ") + ")";
  }

  function row(a) {
    var r = node("div", "ng-rp-row");
    var url = API + "/" + encodeURIComponent(a.name) + "/file";
    var thumb;
    if (!a.ok) { thumb = node("div", "ng-rp-thumb"); }
    else if (a.kind === "video") { thumb = node("video", "ng-rp-thumb"); thumb.src = url; thumb.muted = true; thumb.preload = "metadata"; }
    else { thumb = node("img", "ng-rp-thumb"); thumb.src = url; thumb.loading = "lazy"; }
    r.appendChild(thumb);
    var info = node("div", "ng-rp-info");
    info.appendChild(node("div", "ng-rp-name", a.name));
    var kind = a.ok ? (a.kind + (a.role ? ", " + a.role : ", no role") + ", " + a.size_mb + " MB") : "unusable: " + a.reason;
    info.appendChild(node("div", "ng-rp-meta", kind));
    if (a.ok) info.appendChild(node("div", "ng-rp-meta", packLine(a)));
    r.appendChild(info);
    var acts = node("div", "ng-rp-actions");
    if (a.ok) {
      var mk = node("button", "ng-gen-btn", a.pack ? "Remake pack" : "Make pack");
      mk.type = "button"; mk.style.width = "auto"; mk.disabled = !!working[a.name];
      mk.addEventListener("click", function () { makePack(a.name); });
      acts.appendChild(mk);
    }
    var del = node("button", "ng-gen-btn", "Delete");
    del.type = "button"; del.style.width = "auto";
    del.addEventListener("click", function () { remove(a.name); });
    acts.appendChild(del);
    r.appendChild(acts);
    return r;
  }

  function load() {
    return fetch(API).then(function (r) { return r.json(); }).then(function (j) {
      var list = j.assets || [];
      els.count.textContent = list.length + (list.length === 1 ? " asset" : " assets");
      els.list.innerHTML = "";
      list.forEach(function (a) { els.list.appendChild(row(a)); });
      fillBundlePick(list);
      loadedOnce = true;
      return loadBundles();
    }).catch(function (e) { say("could not load the library: " + e.message); });
  }

  // ---- bundles (routes/h3RefAssetsNG.py /api/ng/h3/ref-bundles): a named list of asset names ----
  var BAPI = "/api/ng/h3/ref-bundles";

  function fillBundlePick(list) {
    var ticked = {};
    els.bpick.querySelectorAll("input:checked").forEach(function (c) { ticked[c.value] = true; });
    els.bpick.innerHTML = "";
    list.filter(function (a) { return a.ok; }).forEach(function (a) {
      var lab = node("label", "ng-rp-bundle-opt");
      var cb = document.createElement("input");
      cb.type = "checkbox"; cb.value = a.name; cb.checked = !!ticked[a.name];
      lab.appendChild(cb);
      lab.appendChild(document.createTextNode(" " + a.name + " (" + a.kind + (a.role ? ", " + a.role : "") + ")"));
      els.bpick.appendChild(lab);
    });
  }

  function bundleRow(b) {
    var r = node("div", "ng-rp-row");
    var info = node("div", "ng-rp-info");
    info.appendChild(node("div", "ng-rp-name", b.name));
    info.appendChild(node("div", "ng-rp-meta", b.ok ? b.assets.join(", ") : "unusable: " + b.reason));
    if (b.ok) info.appendChild(node("div", "ng-rp-meta", b.kinds.image + (b.kinds.image === 1 ? " picture, " : " pictures, ") + b.kinds.video + (b.kinds.video === 1 ? " clip" : " clips")));
    r.appendChild(info);
    var acts = node("div", "ng-rp-actions");
    var del = node("button", "ng-gen-btn", "Delete");
    del.type = "button"; del.style.width = "auto";
    del.addEventListener("click", function () { removeBundle(b.name); });
    acts.appendChild(del);
    r.appendChild(acts);
    return r;
  }

  function loadBundles() {
    return fetch(BAPI).then(function (r) { return r.json(); }).then(function (j) {
      var list = j.bundles || [];
      els.bhead.hidden = !list.length;
      els.blist.innerHTML = "";
      list.forEach(function (b) { els.blist.appendChild(bundleRow(b)); });
    }).catch(function (e) { bsay("could not load bundles: " + e.message); });
  }

  function saveBundle() {
    var names = [];
    els.bpick.querySelectorAll("input:checked").forEach(function (c) { names.push(c.value); });
    els.bsave.disabled = true; bsay("saving...");
    fetch(BAPI, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: els.bname.value.trim(), assets: names }) }).then(function (r) {
      return r.json().then(function (j) { return { r: r, j: j }; });
    }).then(function (x) {
      els.bsave.disabled = false;
      if (!x.r.ok) { bsay(errText(x.r, x.j)); return; }
      bsay("saved bundle " + x.j.name + ". Pick it in the Enhanced H3 library menu.");
      els.bname.value = "";
      els.bpick.querySelectorAll("input:checked").forEach(function (c) { c.checked = false; });
      loadBundles();
    }).catch(function (e) { els.bsave.disabled = false; bsay(e.message); });
  }

  function removeBundle(name) {
    if (!window.confirm("Delete the bundle " + name + "? The assets in it are kept.")) return;
    fetch(BAPI + "/" + encodeURIComponent(name), { method: "DELETE" }).then(function (r) {
      return r.json().then(function (j) { return { r: r, j: j }; });
    }).then(function (x) { bsay(x.r.ok ? "deleted bundle " + name : errText(x.r, x.j)); loadBundles(); });
  }

  function importComfy() {
    var f = els.ifile.files && els.ifile.files[0];
    if (!f) { els.istatus.textContent = "choose a ComfyUI RefPack file first"; return; }
    var fd = new FormData();
    fd.append("file", f);
    fd.append("prefix", f.name.replace(/\.safetensors$/i, "").replace(/[^A-Za-z0-9_-]+/g, "_"));
    els.iimport.disabled = true; els.istatus.textContent = "importing...";
    fetch(API + "/import-comfy", { method: "POST", body: fd }).then(function (r) {
      return r.json().then(function (j) { return { r: r, j: j }; });
    }).then(function (x) {
      els.iimport.disabled = false;
      if (!x.r.ok) { els.istatus.textContent = errText(x.r, x.j); return; }
      var bits = [];
      if (x.j.imported.length) bits.push("imported " + x.j.imported.map(function (a) { return a.name; }).join(", ") + ". Make their packs from the list.");
      x.j.skipped.forEach(function (s) { bits.push("skipped " + s.name + ": " + s.why + "."); });
      els.istatus.textContent = bits.join(" ") || "nothing to import in that file";
      els.ifile.value = "";
      load();
    }).catch(function (e) { els.iimport.disabled = false; els.istatus.textContent = e.message; });
  }

  function makePack(name) {
    working[name] = "making the pack...";
    load();
    fetch(API + "/" + encodeURIComponent(name) + "/pack", { method: "POST" }).then(function (r) {
      return r.json().then(function (j) { return { r: r, j: j }; });
    }).then(function (x) {
      if (!x.r.ok) { delete working[name]; say(name + ": " + errText(x.r, x.j)); return load(); }
      poll(name, x.j.job_id);
    }).catch(function (e) { delete working[name]; say(name + ": " + e.message); load(); });
  }

  function poll(name, jobId) {
    fetch("/api/ng/h3/jobs/" + jobId).then(function (r) { return r.json(); }).then(function (j) {
      if (j.status === "completed" || j.status === "failed" || j.error && j.status !== "queued" && j.status !== "rendering") {
        delete working[name];
        say(j.status === "completed" ? name + ": pack made" : name + ": " + (j.error || "the pack job failed"));
        return load();
      }
      working[name] = j.status === "queued" ? "waiting in the queue..." : "making the pack...";
      load();
      setTimeout(function () { poll(name, jobId); }, 3000);
    }).catch(function () {
      delete working[name]; say(name + ": lost the job (the app may have restarted)"); load();
    });
  }

  function remove(name) {
    if (!window.confirm("Delete the asset " + name + " and its pack?")) return;
    fetch(API + "/" + encodeURIComponent(name), { method: "DELETE" }).then(function (r) {
      return r.json().then(function (j) { return { r: r, j: j }; });
    }).then(function (x) { say(x.r.ok ? "deleted " + name : errText(x.r, x.j)); load(); });
  }

  function save() {
    var f = els.file.files && els.file.files[0];
    if (!f) { say("choose a picture or clip first"); return; }
    var fd = new FormData();
    fd.append("name", els.name.value.trim());
    fd.append("role", els.role.value);
    fd.append("file", f);
    els.save.disabled = true; say("saving...");
    fetch(API, { method: "POST", body: fd }).then(function (r) {
      return r.json().then(function (j) { return { r: r, j: j }; });
    }).then(function (x) {
      els.save.disabled = false;
      if (!x.r.ok) { say(errText(x.r, x.j)); return; }
      say("saved " + x.j.name + ". Make its pack from the list.");
      els.name.value = ""; els.file.value = "";
      load();
    }).catch(function (e) { els.save.disabled = false; say(e.message); });
  }

  function init() {
    if (inited) return;
    inited = true;
    els.save.addEventListener("click", save);
    els.bsave.addEventListener("click", saveBundle);
    els.iimport.addEventListener("click", importComfy);
  }

  function sync(active) {
    refreshEls();
    if (!els.pane || !els.main) return;
    var on = !!(active && active.task === "refpacks");
    els.pane.style.display = on ? "" : "none";
    els.main.style.display = on ? "" : "none";
    if (!on) return;
    var controls = $("ng-controls-pane");
    if (controls) controls.style.display = "none";
    init();
    if (!loadedOnce) load();
  }

  window.RefPacksNG = { sync: sync };
})();
