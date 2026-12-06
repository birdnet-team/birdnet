(function () {
  "use strict";

  function setupDrawer() {
    var toggle = document.querySelector(".bn-nav-toggle");
    var scrim = document.querySelector(".bn-scrim");
    if (!toggle || !scrim) return;
    var body = document.body;

    function set(open) {
      body.classList.toggle("bn-nav-open", open);
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
      toggle.setAttribute("aria-label", open ? "Close the navigation" : "Open the navigation");
      toggle.querySelector("use").setAttribute("href", open ? "#bi-x-lg" : "#bi-list");
      scrim.hidden = !open;
    }

    toggle.addEventListener("click", function () {
      set(!body.classList.contains("bn-nav-open"));
    });
    scrim.addEventListener("click", function () {
      set(false);
    });
    document.addEventListener("keydown", function (event) {
      if (event.key === "Escape" && body.classList.contains("bn-nav-open")) {
        set(false);
        toggle.focus();
      }
    });
    window.matchMedia("(min-width: 1100px)").addEventListener("change", function (mq) {
      if (mq.matches) set(false);
    });
  }

  // The text of a code block without its line numbers.
  function codeText(pre) {
    if (!pre.querySelector(".linenos")) return pre.innerText;
    var copy = pre.cloneNode(true);
    copy.querySelectorAll(".linenos").forEach(function (number) {
      number.remove();
    });
    return copy.textContent;
  }

  // Where the copy button shows without hover (as in the stylesheet), a first line that
  // reaches under it moves down below it.
  var copyAlwaysShown = window.matchMedia("(hover: none), (max-width: 639.98px)");

  function reachesCopyButton(block) {
    var pre = block.querySelector("pre");
    var button = block.querySelector(".bn-copy");
    if (!copyAlwaysShown.matches || !button || !pre.clientWidth) return false;
    var line = document.createRange();
    line.selectNodeContents(pre);
    var walker = document.createTreeWalker(pre, NodeFilter.SHOW_TEXT);
    for (var node = walker.nextNode(); node; node = walker.nextNode()) {
      var end = node.data.indexOf("\n");
      if (end >= 0) {
        line.setEnd(node, end);
        break;
      }
    }
    var right = line.getBoundingClientRect().right + pre.scrollLeft;
    return right > button.getBoundingClientRect().left - 6;
  }

  function setupCopyButtons() {
    var blocks = [];
    document.querySelectorAll("div.highlight").forEach(function (block) {
      var pre = block.querySelector("pre");
      if (!pre || !navigator.clipboard) return;
      blocks.push(block);
      var button = document.createElement("button");
      button.type = "button";
      button.className = "bn-copy";
      button.setAttribute("aria-label", "Copy to clipboard");
      button.innerHTML = '<svg class="bn-icon" aria-hidden="true"><use href="#bi-clipboard"/></svg>';
      button.addEventListener("click", function () {
        navigator.clipboard.writeText(codeText(pre).replace(/\n$/, "")).then(function () {
          button.classList.add("bn-copied");
          button.querySelector("use").setAttribute("href", "#bi-check2");
          setTimeout(function () {
            button.classList.remove("bn-copied");
            button.querySelector("use").setAttribute("href", "#bi-clipboard");
          }, 1500);
        });
      });
      block.appendChild(button);
    });
    function clear(some) {
      some.forEach(function (block) {
        block.classList.remove("bn-copy-clear");
      });
      some.filter(reachesCopyButton).forEach(function (block) {
        block.classList.add("bn-copy-clear");
      });
    }
    copyAlwaysShown.addEventListener("change", function () {
      clear(blocks);
    });
    if (!("ResizeObserver" in window)) {
      clear(blocks);
      return;
    }
    // The width of a pre changes with the window, and from 0 when a tab or dropdown
    // shows it; the padding the class sets does not.
    var observer = new ResizeObserver(function (entries) {
      clear(
        entries.map(function (entry) {
          return entry.target.parentElement;
        })
      );
    });
    blocks.forEach(function (block) {
      observer.observe(block.querySelector("pre"));
    });
  }

  // A table scrolls inside its frame; the frame marks each edge with more of the table
  // behind it, and gives a caption the visible width (--bn-view).
  function wrapTables() {
    document.querySelectorAll(".bn-article table.docutils").forEach(function (table) {
      if (table.parentElement.classList.contains("bn-table-wrap")) return;
      var frame = document.createElement("div");
      frame.className = "bn-table-frame";
      if (table.classList.contains("bn-fit")) frame.classList.add("bn-fit");
      var wrap = document.createElement("div");
      wrap.className = "bn-table-wrap";
      table.parentNode.insertBefore(frame, table);
      frame.appendChild(wrap);
      wrap.appendChild(table);

      function edges() {
        var hidden = wrap.scrollWidth - wrap.clientWidth;
        frame.classList.toggle("bn-more-left", wrap.scrollLeft > 1);
        frame.classList.toggle("bn-more-right", wrap.scrollLeft < hidden - 1);
      }
      // Cells of running text get their minimum width (bn-roomy) only in a table that
      // scrolls without it: a table that fits keeps fitting.
      var prose = table.querySelector("td.bn-prose");
      // A generated table keeps its lists of values on one line where it still fits and
      // gets no taller.
      var lists = table.querySelector(".bn-list");
      function scrolls() {
        return wrap.scrollWidth > wrap.clientWidth + 1;
      }
      function fit() {
        table.classList.remove("bn-roomy");
        if (lists) {
          table.classList.remove("bn-keep-lists");
          var height = table.offsetHeight;
          table.classList.add("bn-keep-lists");
          if (scrolls() || table.offsetHeight > height) {
            table.classList.remove("bn-keep-lists");
          }
        }
        if (prose && scrolls()) table.classList.add("bn-roomy");
      }
      wrap.addEventListener("scroll", edges, { passive: true });
      if ("ResizeObserver" in window) {
        var observer = new ResizeObserver(function () {
          fit();
          wrap.style.setProperty("--bn-view", wrap.clientWidth + "px");
          edges();
        });
        observer.observe(wrap);
        observer.observe(table);
      } else {
        fit();
        edges();
      }
    });
  }

  // A cell of running text (40 characters or more outside code) keeps a minimum width
  // on a narrow screen, where code in other cells may wrap.
  function markProseCells() {
    document.querySelectorAll(".bn-article table.docutils td").forEach(function (cell) {
      var length = 0;
      var walker = document.createTreeWalker(cell, NodeFilter.SHOW_TEXT);
      for (var node = walker.nextNode(); node; node = walker.nextNode()) {
        if (!node.parentElement.closest("code")) length += node.data.trim().length;
      }
      if (length >= 40) cell.classList.add("bn-prose");
    });
  }

  // A table with the class bn-stack is read row by row: each cell after the first gets
  // its column's header as a label, which the stylesheet shows where rows are stacked.
  function stackTables() {
    document.querySelectorAll(".bn-article table.bn-stack").forEach(function (table) {
      var head = table.tHead && table.tHead.rows[table.tHead.rows.length - 1];
      if (!head) return;
      Array.prototype.forEach.call(table.tBodies, function (body) {
        Array.prototype.forEach.call(body.rows, function (row) {
          Array.prototype.forEach.call(row.cells, function (cell, i) {
            var header = head.cells[i];
            if (!i || !header) return;
            if (!cell.textContent.trim() && !cell.querySelector("img")) {
              cell.classList.add("bn-stack-empty");
              return;
            }
            var label = document.createElement("div");
            label.className = "bn-stack-label";
            var source = header.children.length === 1 && header.firstElementChild.matches("p");
            (source ? header.firstElementChild : header).childNodes.forEach(function (node) {
              label.appendChild(node.cloneNode(true));
            });
            cell.insertBefore(label, cell.firstChild);
          });
        });
      });
      table.classList.add("bn-stacked");
    });
  }

  // Punctuation right after inline code stays on the code's line; code that ends a link
  // glues the link, whose other words may still wrap.
  function gluePunctuation() {
    document.querySelectorAll(".bn-article code").forEach(function (code) {
      var item = code;
      while (!item.nextSibling && item.parentElement.matches("a, a > span")) {
        item = item.parentElement;
      }
      var next = item.nextSibling;
      if (!next || next.nodeType !== 3 || !/^[,.;:!?)\]]/.test(next.data)) return;
      var glue = document.createElement("span");
      glue.className = "bn-glue";
      item.parentNode.insertBefore(glue, item);
      glue.appendChild(item);
      glue.appendChild(document.createTextNode(next.data.charAt(0)));
      next.data = next.data.slice(1);
    });
  }

  var BREAK_AFTER = "/._-=(,";

  // A code name split after / . _ - = ( , (not at its start, in a number or before
  // ")"), with camel also between CamelCase words; no piece shorter than 3 characters.
  function wrapPieces(text, camel) {
    var pieces = [];
    var start = 0;
    var inName = false;
    for (var i = 1; i < text.length; i++) {
      var c = text[i - 1];
      var next = text[i];
      var mark = BREAK_AFTER.indexOf(c) >= 0;
      inName = inName || !mark;
      var after =
        mark &&
        inName &&
        BREAK_AFTER.indexOf(next) < 0 &&
        !(c === "(" && next === ")") &&
        !(/[.,]/.test(c) && /\d/.test(text[i - 2] || "") && /\d/.test(next));
      var hump = camel && /[a-z0-9]/.test(c) && /[A-Z]/.test(next);
      if (after || hump) {
        pieces.push(text.slice(start, i));
        start = i;
      }
    }
    pieces.push(text.slice(start));
    return pieces.reduce(function (kept, piece) {
      var last = kept.length - 1;
      if (last >= 0 && (piece.length < 3 || kept[last].length < 3)) kept[last] += piece;
      else kept.push(piece);
      return kept;
    }, []);
  }

  // The breaks are <wbr>; the stylesheet hides those that must not act. With whole, each
  // piece is a span the stylesheet keeps on one line ("-w" never breaks after its "-").
  function addBreakPoints(selector, camel, whole, skip) {
    document.querySelectorAll(selector).forEach(function (span) {
      if (skip && span.closest(skip)) return;
      var pieces = wrapPieces(span.textContent, camel);
      if (pieces.length < 2) return;
      span.textContent = "";
      if (whole) span.classList.add("bn-pieces");
      pieces.forEach(function (piece, i) {
        if (i) span.appendChild(document.createElement("wbr"));
        var part = document.createTextNode(piece);
        if (whole) {
          part = document.createElement("span");
          part.className = "bn-piece";
          part.textContent = piece;
        }
        span.appendChild(part);
      });
    });
  }

  // A long name that fits a line moves there whole; a longer one breaks at its points.
  // In running text bn-fits hides them; in a cell from 1100 px bn-breaks shows them.
  function fitLongNames() {
    var wide = window.matchMedia("(min-width: 1100px)");
    var names = Array.prototype.filter.call(
      document.querySelectorAll(".bn-article code:not(.bn-break)"),
      function (code) {
        return code.querySelector(".bn-wrap wbr") && !code.closest("pre");
      }
    );
    if (!names.length) return;
    function width(code) {
      var sum = 0;
      Array.prototype.forEach.call(code.getClientRects(), function (rect) {
        sum += rect.width;
      });
      return sum;
    }
    function room(code) {
      var block = code.closest("td, th") || code.parentElement;
      while (block && /^inline/.test(getComputedStyle(block).display)) {
        block = block.parentElement;
      }
      var style = getComputedStyle(block);
      return block.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    }
    function check() {
      var cells = names.filter(function (code) {
        return code.closest("td, th");
      });
      cells.forEach(function (code) {
        code.classList.remove("bn-breaks");
      });
      names.forEach(function (code) {
        if (cells.indexOf(code) >= 0) return;
        // A name hidden when measured (an inactive tab) keeps its break points.
        var shown = width(code);
        code.classList.toggle("bn-fits", shown > 0 && shown <= room(code));
      });
      if (!wide.matches) return;
      cells
        .filter(function (code) {
          return width(code) > room(code) + 0.5;
        })
        .forEach(function (code) {
          code.classList.add("bn-breaks");
        });
    }
    check();
    var pending = false;
    window.addEventListener("resize", function () {
      if (pending) return;
      pending = true;
      requestAnimationFrame(function () {
        pending = false;
        check();
      });
    });
    if (document.fonts) document.fonts.ready.then(check);
  }

  // Inline code of fewer than 30 characters with a space: the stylesheet keeps it on one
  // line in running text and in stacked tables.
  function keepShortCodeWhole() {
    document.querySelectorAll(".bn-article code.literal").forEach(function (code) {
      var text = code.textContent;
      if (text.length < 30 && /\s/.test(text.trim()) && !code.closest("pre")) {
        code.classList.add("bn-whole");
      }
    });
  }

  function setupScrollSpy() {
    var toc = document.querySelector(".bn-toc");
    var links = Array.prototype.slice.call(document.querySelectorAll(".bn-toc a[href^='#']"));
    if (!links.length || !("IntersectionObserver" in window)) return;
    var targets = [];
    links.forEach(function (link) {
      var id = decodeURIComponent(link.getAttribute("href").slice(1));
      var target = id && document.getElementById(id);
      if (!target) return;
      // An API object's anchor is its signature; watching the whole object keeps
      // it marked while its description is read.
      if (target.matches("dl > dt.sig")) target = target.parentElement;
      targets.push({ element: target, link: link, visible: false });
    });

    // Scrolls only the list, never the page.
    function reveal(link) {
      if (!toc.clientHeight) return;
      var box = toc.getBoundingClientRect();
      var header = document.querySelector(".bn-header");
      var top = Math.max(box.top, header ? header.getBoundingClientRect().bottom : 0);
      var bottom = Math.min(box.bottom, window.innerHeight);
      var r = link.getBoundingClientRect();
      if (r.top < top) {
        var up = toc.scrollTop - (top - r.top + 24);
        // Near the start, the list shows from its title.
        toc.scrollTop = up < 48 ? 0 : up;
      } else if (r.bottom > bottom) {
        toc.scrollTop += r.bottom - bottom + 24;
      }
    }

    function mark() {
      var current = null;
      targets.forEach(function (target) {
        if (target.visible) current = target.link;
      });
      if (!current) return;
      links.forEach(function (link) {
        link.classList.toggle("bn-current", link === current);
      });
      reveal(current);
    }

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          targets.forEach(function (target) {
            if (target.element === entry.target) target.visible = entry.isIntersecting;
          });
        });
        mark();
      },
      { rootMargin: "-64px 0px -60% 0px" }
    );
    targets.forEach(function (target) {
      observer.observe(target.element);
    });
  }

  function fillSearchFields() {
    var query = new URLSearchParams(location.search).get("q");
    if (!query) return;
    document.querySelectorAll(".bn-search input, .bn-drawer-search input").forEach(function (input) {
      input.value = query;
    });
  }

  function init() {
    setupDrawer();
    setupCopyButtons();
    addBreakPoints(
      ".bn-article table.docutils td code .pre, .bn-article table.docutils th code .pre",
      false,
      true
    );
    // A long name in running text wraps at those points before it wraps anywhere.
    addBreakPoints(".bn-article code .bn-wrap > .pre", false, false, "table, pre");
    fitLongNames();
    keepShortCodeWhole();
    markProseCells();
    stackTables();
    gluePunctuation();
    wrapTables();
    addBreakPoints(".bn-toc code .pre", true, false);
    setupScrollSpy();
    fillSearchFields();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
