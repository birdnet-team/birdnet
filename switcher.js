/* Version switcher of the published docs. The docs workflow deploys it to the
 * gh-pages root, and every version loads it from there. */
(function () {
  "use strict";

  // The site root is wherever this script was served from. Pages outside it, such
  // as a local build opened via file://, get no switcher.
  var script = document.currentScript;
  if (!script || !script.src) return;
  var base = script.src.replace(/switcher\.js.*$/, "");
  if (location.href.indexOf(base) !== 0) return;
  var m = location.href
    .slice(base.length)
    .match(/^(stable|dev|v[0-9][^/]*)(?:\/(.*))?$/);
  if (!m) return;
  var current = m[1];
  var rest = m[2] || "";

  function matches(entry) {
    return (
      entry.path === current ||
      (entry.aliases || []).indexOf(current) !== -1
    );
  }

  function build(versions) {
    var select = document.createElement("select");
    select.setAttribute("aria-label", "Documentation version");
    var matched = false;
    versions.forEach(function (v) {
      var opt = document.createElement("option");
      opt.value = v.path;
      opt.textContent = v.name;
      opt.selected = matches(v);
      if (opt.selected) matched = true;
      select.appendChild(opt);
    });
    if (!matched) {
      // versions.json is cached for 10 minutes, so a version published since can be
      // missing: show the one being viewed rather than the first entry.
      var here = document.createElement("option");
      here.textContent = current;
      here.disabled = true;
      here.selected = true;
      select.insertBefore(here, select.firstChild);
    }
    select.addEventListener("change", function () {
      // Keep the page path; 404.html catches pages a version doesn't have.
      location.href = base + select.value + "/" + rest;
    });
    return select;
  }

  function mountBirdnet(versions) {
    var slots = document.querySelectorAll(".bn-version-slot");
    if (!slots.length) return false;
    Array.prototype.forEach.call(slots, function (slot) {
      slot.textContent = "";
      slot.appendChild(build(versions));
    });
    return true;
  }

  // Releases up to v1.6.0 use alabaster: the switcher goes under the project name
  // in the sidebar, styled like the sidebar's search field.
  function mountAlabaster(select) {
    var sidebar = document.querySelector("div.sphinxsidebarwrapper");
    if (!sidebar) return false;
    var logos = sidebar.querySelectorAll(":scope > .logo");
    var after = logos.length ? logos[logos.length - 1].nextSibling : sidebar.firstChild;
    var line = document.createElement("p");
    var label = document.createElement("label");
    label.textContent = "Version ";
    select.style.cssText =
      "max-width:100%;padding:2px 4px;border:1px solid #ccc;border-radius:0;" +
      "background:#fff;color:#3e4349;font-family:inherit;font-size:1em;cursor:pointer";
    label.appendChild(select);
    line.appendChild(label);
    sidebar.insertBefore(line, after);
    return true;
  }

  function mountFallback(select) {
    var box = document.createElement("div");
    box.style.cssText =
      "position:fixed;bottom:12px;left:12px;z-index:1000;" +
      "background:#1a1a1a;color:#fcfcfc;border-radius:4px;" +
      "padding:6px 10px;font-size:13px;font-family:sans-serif;" +
      "box-shadow:0 1px 4px rgba(0,0,0,.4)";
    var label = document.createElement("label");
    label.textContent = "Version: ";
    select.style.cssText =
      "background-color:#1a1a1a;color:#fcfcfc;border:none;font-size:13px";
    // The popup's background is the browser's, so options get both colours.
    Array.prototype.forEach.call(select.options, function (opt) {
      opt.style.backgroundColor = "#1a1a1a";
      opt.style.color = "#fcfcfc";
    });
    label.appendChild(select);
    box.appendChild(label);
    document.body.appendChild(box);
  }

  // This script runs from <head>, so the sidebar it mounts into may not exist
  // yet when a cached versions.json resolves immediately.
  function whenReady(fn) {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", fn);
    } else {
      fn();
    }
  }

  // Pages of other versions point to the same page in the stable release.
  function banner(versions) {
    var stable = null;
    versions.forEach(function (v) {
      if (v.path === "stable") stable = v;
    });
    if (!stable || matches(stable)) return;
    var label = (stable.aliases && stable.aliases[0]) || "stable";
    var box = document.createElement("div");
    box.setAttribute("role", "note");
    var text = document.createElement("span");
    text.textContent =
      current === "dev"
        ? "This is the documentation of the unreleased development version."
        : "This is the documentation of birdnet " + current + ".";
    var link = document.createElement("a");
    link.href = base + "stable/" + rest;
    link.textContent = "Go to the documentation of the current version, " + label;
    box.appendChild(text);
    box.appendChild(link);

    var slot = document.querySelector(".bn-banner-slot");
    if (slot) {
      box.className = "bn-banner";
      slot.appendChild(box);
      return;
    }
    box.style.cssText =
      "display:flex;flex-wrap:wrap;gap:4px 12px;margin:0 0 16px;" +
      "padding:10px 14px;border-radius:8px;background:#fdf0d5;" +
      "color:#7c4a03;font-size:14px;line-height:1.5";
    link.style.cssText = "color:#7c4a03;font-weight:600;text-decoration:underline";
    var content = document.querySelector("div.body") || document.body;
    content.insertBefore(box, content.firstChild);
  }

  fetch(base + "versions.json")
    .then(function (r) {
      return r.ok ? r.json() : null;
    })
    .then(function (versions) {
      if (!versions || versions.length < 2) return;
      whenReady(function () {
        if (!mountBirdnet(versions)) {
          var select = build(versions);
          if (!mountAlabaster(select)) mountFallback(select);
        }
        banner(versions);
      });
    })
    .catch(function () {
      /* no versions.json (e.g. local build): no switcher */
    });
})();
