// Enhanced H3: re-roll one window of a finished chained render and choose how each seam is joined.
// The panel sits under the video. It lists the windows (prompt, seed, a start-frame option, a
// Reroll button), a join choice for each seam, and the film versions made so far. The server side
// is routes/h3_rerollNG.py; the one-window job it starts is polled by enhancedh3NG.js like any
// other render, which calls show() again when it ends.
(function () {
  "use strict";

  var API = "/api/ng/h3/jobs/";
  var host = null;     // the panel's container, set by init()
  var hooks = null;    // {startPolling(jobId), playUrl(url), say(text)} from enhancedh3NG.js
  var current = null;  // source job id the panel is showing

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function api(path, method, body) {
    return fetch(API + path, {
      method: method || "GET",
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined
    }).then(function (r) { return r.json().then(function (b) { return { ok: r.ok, body: b }; }); });
  }

  // The seams as the person has set them now: [{seam, type, seconds}]
  function readJoins() {
    return [].map.call(host.querySelectorAll(".eh3-seam"), function (row) {
      return { seam: parseInt(row.dataset.seam, 10), type: row.querySelector("select").value,
        seconds: parseFloat(row.querySelector("input").value) || 0.5 };
    });
  }

  function seamRow(join, info) {
    var row = el("div", "ng-eh3-grid eh3-seam");
    row.dataset.seam = String(join.seam);
    row.appendChild(el("span", "ng-gen-label", "Join " + join.seam + " → " + (join.seam + 1)));
    var sel = el("select", "ng-gen-input");
    var names = { cut: "Hard cut", dissolve: "Dissolve", fade: "Fade through black", audio_lead: "Sound leads picture" };
    info.join_types.forEach(function (t) {
      var o = el("option", "", names[t] || t);
      o.value = t;
      if (t === join.type) o.selected = true;
      sel.appendChild(o);
    });
    var secs = el("input", "ng-gen-input");
    secs.type = "number"; secs.min = info.min_seconds; secs.max = info.max_seconds; secs.step = "0.25";
    secs.value = join.seconds; secs.title = "seconds";
    var sync = function () { secs.disabled = sel.value === "cut"; };
    sel.onchange = sync; sync();
    row.appendChild(sel); row.appendChild(secs);
    return row;
  }

  // "Ask Gemma": a note on what the person sees (optional), then Gemma's read of the window. Its
  // rewrite goes into the prompt box, the original can be put back, and nothing renders until Reroll.
  function gemmaRow(w, ta) {
    var wrap = el("div");
    var line = el("div", "ng-eh3-grid");
    var note = el("input", "ng-gen-input");
    note.type = "text"; note.placeholder = "What do you see? (optional, e.g. the shirt should stay pale)";
    var ask = el("button", "ng-gen-btn", "Ask Gemma");
    ask.type = "button"; ask.style.width = "auto";
    ask.title = "Gemma looks at this window and the start of the video, says what differs, and rewrites the prompt. About a minute.";
    var out = el("div", "ng-gen-status");
    out.style.cssText = "text-transform: none; letter-spacing: 0";
    ask.onclick = function () {
      ask.disabled = true;
      out.textContent = "Gemma is looking at window " + w.index + "...";
      api(current + "/windows/" + w.index + "/critique", "POST", { note: note.value }).then(function (r) {
        ask.disabled = false;
        out.textContent = "";
        if (!r.ok) { out.textContent = r.body.error || "Gemma could not answer."; return; }
        showCritique(out, r.body, ta);
      }).catch(function (e) { ask.disabled = false; out.textContent = e.message; });
    };
    line.appendChild(note); line.appendChild(ask);
    wrap.appendChild(line); wrap.appendChild(out);
    return wrap;
  }

  // "Describe this clip": what Qwen literally sees in each frame, one line per picture, WITHOUT being told the prompt and
  // without a verdict. The person reads the lines next to the pictures and decides. About 1-2 minutes; the model is
  // started for the call and stopped afterwards. Nothing is changed.
  function describeRow(windowIndex) {
    var wrap = el("div");
    var btn = el("button", "ng-gen-btn", "Describe this clip");
    btn.type = "button"; btn.style.width = "auto";
    btn.title = "Qwen looks at the frames (it is not shown your prompt) and says, picture by picture, where the character is and what is holding them up. No verdict: you compare it with what you meant.";
    var out = el("div", "ng-gen-status");
    out.style.cssText = "text-transform: none; letter-spacing: 0";
    btn.onclick = function () {
      btn.disabled = true;
      out.textContent = "Qwen is looking at the clip (starting it can take a minute)...";
      var body = windowIndex ? { window: windowIndex } : {};
      api(current + "/describe", "POST", body).then(function (r) {
        btn.disabled = false;
        out.textContent = "";
        if (!r.ok) { out.textContent = r.body.error || "Qwen could not answer."; return; }
        showDescription(out, r.body, windowIndex);
      }).catch(function (e) { btn.disabled = false; out.textContent = e.message; });
    };
    wrap.appendChild(btn); wrap.appendChild(out);
    return wrap;
  }

  function showDescription(out, d, windowIndex) {
    out.textContent = "";
    out.appendChild(el("div", "", "What the model sees in " + d.target + " (" + d.seconds + " s), not told your prompt. " +
      "It can be wrong: it has called a safe landing a fall and the reverse. Check against the pictures."));
    d.rows.forEach(function (row) {
      var line = el("div");
      line.style.cssText = "display: flex; align-items: flex-start; gap: 0.8rem; margin-top: 0.5rem; width: 100%";
      var img = el("img");
      img.src = "data:image/jpeg;base64," + row.jpeg;
      img.style.cssText = "width: 9rem; height: auto; flex: none; border-radius: 4px";
      img.title = row.t + " s";
      line.appendChild(img);
      var txt = el("div", "", row.t + " s: " + (row.note || "(no note for this picture)"));
      txt.style.cssText = "flex: 1 1 0; min-width: 0";
      line.appendChild(txt);
      out.appendChild(line);
    });
    if (d.ending) out.appendChild(el("div", "", "Ending: " + d.ending));
    if (d.raw) out.appendChild(el("div", "", d.raw));
    out.appendChild(askBox(windowIndex));
    if (d.prompt) {
      var det = el("details");
      det.appendChild(el("summary", "", "The prompt it was made from"));
      det.appendChild(el("div", "", d.prompt));
      out.appendChild(det);
    }
  }

  // Talk back to the model about the clip: it is shown the pictures you name ("pictures 12 to 15", "at 3.5 s") or the
  // whole strip, plus the conversation so far, and answers from what it sees. The pictures it was shown come back so
  // an answer can be checked by eye. It is still not told the prompt: say what you meant if you want it to weigh that.
  function askBox(windowIndex) {
    var wrap = el("div");
    wrap.style.cssText = "margin-top: 0.8rem";
    wrap.appendChild(el("div", "ng-gen-label", "Ask Qwen about this clip"));
    var log = el("div");
    var input = el("textarea", "ng-gen-input");
    input.rows = 2;
    input.placeholder = "e.g. What is under her feet in pictures 12 to 15? Or: she was meant to climb onto the fire escape; does she?";
    var go = el("button", "ng-gen-btn", "Ask");
    go.type = "button"; go.style.width = "auto";
    var history = [];
    function send() {
      var q = input.value.trim();
      if (!q || go.disabled) return;
      go.disabled = true;
      var turn = el("div");
      turn.style.cssText = "margin-top: 0.6rem";
      turn.appendChild(el("div", "", "You: " + q));
      var reply = el("div", "", "Qwen is looking...");
      turn.appendChild(reply);
      log.appendChild(turn);
      input.value = "";
      var body = { question: q, history: history };
      if (windowIndex) body.window = windowIndex;
      api(current + "/ask", "POST", body).then(function (r) {
        go.disabled = false;
        if (!r.ok) { reply.textContent = r.body.error || "Qwen could not answer."; return; }
        reply.textContent = "Qwen: " + r.body.answer;
        history.push({ q: q, a: r.body.answer });
        var strip = el("div");
        strip.style.cssText = "display: flex; flex-wrap: wrap; gap: 0.3rem; margin-top: 0.3rem";
        r.body.pictures.forEach(function (p) {
          var img = el("img");
          img.src = "data:image/jpeg;base64," + p.jpeg;
          img.style.cssText = "width: 6rem; height: auto; border-radius: 4px";
          img.title = (p.n ? "picture " + p.n + " (" : "frame at ") + p.t + (p.n ? " s)" : " s");
          strip.appendChild(img);
        });
        turn.appendChild(strip);
      }).catch(function (e) { go.disabled = false; reply.textContent = e.message; });
    }
    go.onclick = send;
    input.onkeydown = function (e) { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) send(); };
    wrap.appendChild(log); wrap.appendChild(input); wrap.appendChild(go);
    return wrap;
  }

  function showCritique(out, c, ta) {
    out.textContent = "";
    var add = function (cls, text) { var e = el("div", cls, text); out.appendChild(e); return e; };
    if (c.anchor_look) add("", "Start of the video: " + c.anchor_look);
    if (c.window_look) add("", "This window: " + c.window_look);
    add("", "Motion score " + c.motion + " (below 3 is nearly still, 5 to 8 gentle).");
    if (!c.differences.length) add("", "Gemma found nothing to change.");
    c.differences.forEach(function (d) {
      add("", "\u2022 [" + d.kind + "] " + d.what + (d.seen_in ? " (" + d.seen_in + ")" : "") +
        (d.likely_cause ? " \u2014 probably: " + d.likely_cause : ""));
    });
    if (c.warning) add("", c.warning + ".");
    if (c.rewrite && c.rewrite !== ta.value.trim()) {
      var original = ta.value;
      ta.value = c.rewrite;
      add("", "Gemma's rewrite is in the box above. Read it, change what you like, then Reroll.");
      var back = el("button", "ng-gen-btn", "Put my original prompt back");
      back.type = "button"; back.style.width = "auto";
      back.onclick = function () { ta.value = original; back.disabled = true; };
      out.appendChild(back);
    }
  }

  function windowRow(w, info) {
    var box = el("div", "ng-eh3-window");
    box.appendChild(el("div", "ng-gen-label", "Window " + w.index + (w.rerolled ? " (rerolled)" : "") +
      (w.seed != null ? " · seed " + w.seed : "")));
    var ta = el("textarea", "ng-gen-input");
    ta.rows = 4; ta.value = w.prompt || "";
    var controls = el("div", "ng-eh3-grid");
    var seed = el("input", "ng-gen-input");
    seed.type = "number"; seed.placeholder = "new random seed";
    controls.appendChild(seed);
    var from = null;
    if (w.index > 1) {
      var lab = el("label", "ng-checkbox-row");
      from = el("input"); from.type = "checkbox"; from.checked = true;
      lab.appendChild(from);
      lab.appendChild(document.createTextNode(" Start from the previous window's last frame"));
      controls.appendChild(lab);
    }
    var play = el("button", "ng-gen-btn", "Play this window");
    play.type = "button"; play.style.width = "auto";
    play.onclick = function () { hooks.playUrl(API + current + "/windows/" + w.index + "/video?v=" + Date.now()); };
    var go = el("button", "ng-gen-btn", "Reroll window " + w.index);
    go.type = "button"; go.style.width = "auto";
    go.onclick = function () {
      var body = { window: w.index, prompt: ta.value, from_previous: from ? from.checked : false, joins: readJoins() };
      if (seed.value) body.seed = parseInt(seed.value, 10);
      go.disabled = true;
      hooks.say("Starting the re-roll of window " + w.index + "...");
      api(current + "/reroll", "POST", body).then(function (r) {
        go.disabled = false;
        if (!r.ok || !r.body.job_id) { hooks.say(r.body.error || "Could not start the re-roll."); return; }
        hooks.startPolling(r.body.job_id);
      });
    };
    controls.appendChild(play); controls.appendChild(go);
    box.appendChild(ta); box.appendChild(controls);
    box.appendChild(gemmaRow(w, ta));
    box.appendChild(describeRow(w.index));
    return box;
  }

  function draw(info) {
    host.textContent = "";
    host.appendChild(el("div", "ng-gen-label", "Reroll one window"));
    host.appendChild(el("div", "ng-gen-status",
      "A re-roll renders only that window again (about a sixth of the original time) and joins it back in. " +
      "The windows after it are kept as they are, so the join is a cut, dissolve or fade, not a continuation."));
    var windows = el("div");
    info.windows.forEach(function (w, i) {
      windows.appendChild(windowRow(w, info));
      if (i < info.joins.length) windows.appendChild(seamRow(info.joins[i], info));
    });
    host.appendChild(windows);
    var bar = el("div", "ng-gen-action-bar");
    var apply = el("button", "ng-gen-btn", "Join again with these joins");
    apply.type = "button"; apply.style.width = "auto";
    apply.onclick = function () {
      apply.disabled = true;
      hooks.say("Joining...");
      api(current + "/restitch", "POST", { joins: readJoins() }).then(function (r) {
        apply.disabled = false;
        if (!r.ok) { hooks.say(r.body.error || "Could not join."); return; }
        hooks.say("Joined: version " + r.body.version.n + ".");
        hooks.playUrl(API + current + "/video?v=" + Date.now());
        draw(r.body);
      });
    };
    bar.appendChild(apply);
    host.appendChild(bar);
    if (info.versions.length > 1) {
      var vrow = el("div", "ng-eh3-grid");
      vrow.appendChild(el("span", "ng-gen-label", "Versions"));
      info.versions.forEach(function (v) {
        var b = el("button", "ng-gen-btn", v.n === 0 ? "Original" : "v" + v.n);
        b.type = "button"; b.style.width = "auto"; b.title = v.label;
        b.onclick = function () { hooks.playUrl(API + current + "/versions/" + v.n + "/video?v=" + Date.now()); };
        vrow.appendChild(b);
      });
      host.appendChild(vrow);
    }
    host.style.display = "";
  }

  function drawSingle() {
    host.textContent = "";
    host.appendChild(el("div", "ng-gen-label", "Check this clip"));
    host.appendChild(describeRow(null));
    host.style.display = "";
  }

  // Show the panel for a finished render; a single-window render has nothing to reroll.
  function show(jobId) {
    if (!host) return;
    current = jobId;
    api(jobId + "/windows").then(function (r) {
      if (r.ok) { draw(r.body); return; }
      // A single-window render has nothing to reroll, but its clip can still be described.
      if (/single window/i.test(String(r.body && r.body.error || ""))) { drawSingle(); return; }
      host.style.display = "none";
    }).catch(function () { host.style.display = "none"; });
  }

  function hide() { if (host) { host.style.display = "none"; host.textContent = ""; } }

  function init(container, h) { host = container; hooks = h; }

  window.EnhancedH3RerollNG = { init: init, show: show, hide: hide };
})();
