(() => {
  "use strict";

  const prefersReducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;

  /* ------------------------------------------------------------------------
     1. Subtle Pointer-Origin Ripple Feedback on Buttons
     ------------------------------------------------------------------------ */
  function attachRipples() {
    if (prefersReducedMotion) return;
    document.querySelectorAll(".btn, .icon-btn").forEach((btn) => {
      btn.addEventListener("pointerdown", (e) => {
        const rect = btn.getBoundingClientRect();
        const size = Math.max(rect.width, rect.height);
        const ripple = document.createElement("span");
        ripple.className = "ripple-circle";
        ripple.style.width = `${size}px`;
        ripple.style.height = `${size}px`;
        ripple.style.left = `${e.clientX - rect.left - size / 2}px`;
        ripple.style.top = `${e.clientY - rect.top - size / 2}px`;
        btn.appendChild(ripple);
        ripple.addEventListener("animationend", () => ripple.remove(), {
          once: true,
        });
      });
    });
  }

  /* ------------------------------------------------------------------------
     2. Desktop Navigation Active-Section Scroll-Spy & Sliding Indicator
     ------------------------------------------------------------------------ */
  function initScrollSpy() {
    const nav = document.querySelector(".desktop-nav");
    const links = Array.from(document.querySelectorAll(".desktop-nav .nav-link"));
    const indicator = document.querySelector(".nav-indicator");
    if (!nav || !links.length || !indicator) return;

    const sections = links
      .map((link) => document.getElementById(link.dataset.section))
      .filter(Boolean);

    function setActive(sectionId) {
      let activeLink = null;
      links.forEach((link) => {
        const match = link.dataset.section === sectionId;
        link.classList.toggle("is-active", match);
        if (match) activeLink = link;
      });

      if (activeLink && nav.offsetParent !== null) {
        const navRect = nav.getBoundingClientRect();
        const linkRect = activeLink.getBoundingClientRect();
        indicator.style.width = `${linkRect.width - 16}px`;
        indicator.style.transform = `translateX(${linkRect.left - navRect.left + 8}px)`;
        indicator.style.opacity = "1";
      } else {
        indicator.style.opacity = "0";
      }
    }

    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length) {
          setActive(visible[0].target.id);
        }
      },
      { rootMargin: "-25% 0px -55% 0px", threshold: [0.1, 0.3, 0.6] }
    );

    sections.forEach((sec) => observer.observe(sec));

    window.addEventListener("resize", () => {
      const current = links.find((l) => l.classList.contains("is-active"));
      if (current) setActive(current.dataset.section);
    });
  }

  /* ------------------------------------------------------------------------
     3. Mobile Slide-In Drawer
     ------------------------------------------------------------------------ */
  function initMobileDrawer() {
    const openBtn = document.getElementById("mobile-menu-open");
    const closeBtn = document.getElementById("mobile-menu-close");
    const drawer = document.getElementById("mobile-drawer");
    const backdrop = document.getElementById("drawer-backdrop");
    if (!openBtn || !closeBtn || !drawer || !backdrop) return;

    function openDrawer() {
      backdrop.hidden = false;
      requestAnimationFrame(() => {
        backdrop.classList.add("is-open");
        drawer.classList.add("is-open");
      });
      drawer.setAttribute("aria-hidden", "false");
      openBtn.setAttribute("aria-expanded", "true");
      document.body.style.overflow = "hidden";
      closeBtn.focus();
    }

    function closeDrawer() {
      backdrop.classList.remove("is-open");
      drawer.classList.remove("is-open");
      drawer.setAttribute("aria-hidden", "true");
      openBtn.setAttribute("aria-expanded", "false");
      document.body.style.overflow = "";
      setTimeout(() => {
        if (!drawer.classList.contains("is-open")) backdrop.hidden = true;
      }, 240);
      openBtn.focus();
    }

    openBtn.addEventListener("click", openDrawer);
    closeBtn.addEventListener("click", closeDrawer);
    backdrop.addEventListener("click", closeDrawer);

    drawer.querySelectorAll(".drawer-link").forEach((link) => {
      link.addEventListener("click", closeDrawer);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawer.classList.contains("is-open")) {
        closeDrawer();
      }
    });
  }

  /* ------------------------------------------------------------------------
     4. Interactive Architecture Inspector & Editable Mermaid Blueprint
     ------------------------------------------------------------------------ */
  const ARCH_NODES = {
    input: {
      badge: "INGESTION",
      file: "src/analyze_email.py & app/app.py",
      title: "Structured Email Input",
      desc: "Captures email subject, sender address, and body from interactive CLI stdin prompts or the Streamlit form. Model 2 receives subject and body only, while heuristics also inspect the sender header.",
      meta: [
        ["Fields", "subject, sender, body"],
        ["Network Calls", "0 (100% offline)"],
      ],
    },
    model1: {
      badge: "MODEL 1",
      file: "src/train_model.py",
      title: "SpamAssassin TF-IDF + Logistic Regression",
      desc: "Trained on 3,000 parsed Apache SpamAssassin emails (2,400 train / 600 test) using 30,000 1-2 n-gram TF-IDF features with English stop-word removal disabled.",
      meta: [
        ["Artifact", "models/best_model.joblib"],
        ["Held-out F1", "0.9744 (0 FP, 5 FN)"],
      ],
    },
    out1: {
      badge: "SECTION 1",
      file: "reports/model_metrics.json",
      title: "Spam Signal Output",
      desc: "Reports Legitimate-like vs. Spam-like classification alongside Model 1's raw spam-trained score. Kept strictly separate from Model 2 and heuristic counts.",
      meta: [
        ["Classes", "Legitimate-like (0) / Spam-like (1)"],
        ["Score Type", "Uncalibrated spam-trained score"],
      ],
    },
    model2: {
      badge: "MODEL 2",
      file: "src/phishing_inference.py",
      title: "MeAJOR Phishing/Malicious-Email Detector",
      desc: "Loads the saved joblib bundle read-only, reuses normalize_email_text(subject, body) from src/prepare_phishing_text.py, and applies the TREC6 validation-selected threshold (0.6353).",
      meta: [
        ["Entry Function", "predict_phishing(subject, body)"],
        ["Score Type", "Uncalibrated classifier score"],
      ],
    },
    out2: {
      badge: "SECTION 2",
      file: "reports/phishing/phishing_model_metrics.json",
      title: "Phishing / Malicious Classification",
      desc: "Compares Model 2's raw score against the locked 0.6353 validation threshold, lists top matched TF-IDF terms, and explicitly states that MeAJOR includes spam/scam alongside phishing.",
      meta: [
        ["TREC7 Test F1", "0.8330 (PR-AUC 0.9384)"],
        ["Sensitivity Check", "0.8326 excl. 161 near-dups"],
      ],
    },
    security: {
      badge: "HEURISTICS",
      file: "src/security_analyzer.py & src/brand_detector.py",
      title: "Offline Security Analyzer",
      desc: "Runs deterministic static checks on sender headers (email.utils.parseaddr), brand-to-domain allowlists (data/config/trusted_brands.json), and URL structures without visiting links.",
      meta: [
        ["Entry Function", "analyze_email_security(...)"],
        ["URL Network Access", "Disabled (text-only inspection)"],
      ],
    },
    out3: {
      badge: "SECTION 3",
      file: "data/config/trusted_brands.json",
      title: "Actionable Security Indicators",
      desc: "Reports total warnings across sender anomalies, brand impersonation mismatches (e.g., SBI allowlist checks), and per-URL risk indicators such as IP hosts, shorteners, Punycode, and HTTP.",
      meta: [
        ["Return Keys", "sender, brand, url_analysis"],
        ["Purpose", "Explainable triage indicators"],
      ],
    },
    interfaces: {
      badge: "OUTPUT",
      file: "src/analyze_email.py & app/app.py",
      title: "Fault-Isolated CLI & Streamlit UI",
      desc: "Each analysis layer executes inside isolated error handling so a missing or corrupt model never crashes the rest of the triage pipeline. Streamlit also tracks live session scan history.",
      meta: [
        ["CLI", "python3 src/analyze_email.py"],
        ["Dashboard", "streamlit run app/app.py"],
      ],
    },
  };

  const DEFAULT_MERMAID = `flowchart TD
    Input["Email Input: Subject, Sender, Body"] --> M1["Model 1: SpamAssassin Pipeline - TF-IDF + Logistic Regression"]
    Input --> Norm["Placeholder-Aware Normalization - Subject + Body Only"]
    Norm --> M2["Model 2: MeAJOR Classifier - Threshold 0.6353"]
    Input --> Sec["Heuristic Security Analyzer - Offline Static Checks"]

    Sec --> SenderCheck["Sender Analysis - analyze_sender"]
    Sec --> BrandCheck["Brand Impersonation - trusted_brands.json"]
    Sec --> URLCheck["URL Inspection - extract_urls & analyze_url"]

    M1 --> Out1["Section 1: Spam-like vs Legitimate-like + Uncalibrated Score"]
    M2 --> Out2["Section 2: Benign vs Phishing/Malicious + Score & Threshold"]
    SenderCheck --> Out3["Section 3: Security Warnings - Sender, Brand & URL Indicators"]
    BrandCheck --> Out3
    URLCheck --> Out3

    Out1 --> UI["CLI (src/analyze_email.py) & Streamlit Dashboard (app/app.py)"]
    Out2 --> UI
    Out3 --> UI`;

  function initArchitecture() {
    const viewButtons = document.querySelectorAll("[data-arch-view]");
    const diagramView = document.getElementById("arch-diagram-view");
    const editorView = document.getElementById("arch-editor-view");
    const textarea = document.getElementById("mermaid-textarea");
    const resetBtn = document.getElementById("mermaid-reset");
    const copyBtn = document.getElementById("mermaid-copy");

    if (textarea) textarea.value = DEFAULT_MERMAID;

    viewButtons.forEach((btn) => {
      btn.addEventListener("click", () => {
        const view = btn.dataset.archView;
        viewButtons.forEach((b) => {
          const active = b === btn;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
        if (diagramView && editorView) {
          diagramView.hidden = view !== "diagram";
          editorView.hidden = view !== "editor";
        }
      });
    });

    if (resetBtn && textarea) {
      resetBtn.addEventListener("click", () => {
        textarea.value = DEFAULT_MERMAID;
      });
    }

    if (copyBtn && textarea) {
      copyBtn.addEventListener("click", () => {
        copyText(textarea.value, copyBtn, "Copy Mermaid");
      });
    }

    // Node selection inspector
    const nodes = document.querySelectorAll(".arch-node");
    const badgeEl = document.getElementById("inspector-badge");
    const fileEl = document.getElementById("inspector-file");
    const titleEl = document.getElementById("inspector-title");
    const descEl = document.getElementById("inspector-desc");
    const metaEl = document.getElementById("inspector-meta");

    function selectNode(nodeEl) {
      const key = nodeEl.dataset.node;
      const data = ARCH_NODES[key];
      if (!data) return;

      nodes.forEach((n) => n.classList.remove("is-selected"));
      nodeEl.classList.add("is-selected");

      badgeEl.textContent = data.badge;
      fileEl.textContent = data.file;
      titleEl.textContent = data.title;
      descEl.textContent = data.desc;

      metaEl.innerHTML = "";
      data.meta.forEach(([label, value]) => {
        const row = document.createElement("div");
        const span = document.createElement("span");
        span.textContent = label;
        const code = document.createElement("code");
        code.textContent = value;
        row.append(span, code);
        metaEl.appendChild(row);
      });
    }

    nodes.forEach((node) => {
      node.addEventListener("click", () => selectNode(node));
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          selectNode(node);
        }
      });
    });
  }

  /* ------------------------------------------------------------------------
     5. Performance Tabs (Model 2 vs Model 1)
     ------------------------------------------------------------------------ */
  function initPerformanceTabs() {
    const tabs = document.querySelectorAll("[data-perf-tab]");
    const panelM2 = document.getElementById("perf-model2");
    const panelM1 = document.getElementById("perf-model1");
    if (!tabs.length || !panelM2 || !panelM1) return;

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.perfTab;
        tabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("is-active", active);
          t.setAttribute("aria-selected", String(active));
        });
        panelM2.hidden = target !== "model2";
        panelM1.hidden = target !== "model1";
      });
    });
  }

  /* ------------------------------------------------------------------------
     6. Screenshot Lightbox Gallery (with Keyboard Navigation)
     ------------------------------------------------------------------------ */
  const SCREENSHOTS = [
    {
      src: "screenshots/dashboard_overview.png",
      title: "1. Landing View & Dual-Model Sidebar",
      caption:
        "Model 1 (SpamAssassin F1 0.9744), Model 2 (MeAJOR TREC7 F1 0.8330, PR-AUC 0.9384, threshold 0.6353), live session counter, and email analysis form.",
      alt: "Streamlit dashboard landing view with dual-model sidebar metrics and email input fields",
    },
    {
      src: "screenshots/suspicious_analysis.png",
      title: "2. Independent ML Results (Sample B)",
      caption:
        "Model 1 classifies as Spam-like (72.41%) and Model 2 classifies as Phishing / Malicious (0.9710 vs. saved threshold 0.6353) with uncalibrated score disclaimers.",
      alt: "Streamlit results showing Model 1 SpamAssassin and Model 2 MeAJOR outputs independently",
    },
    {
      src: "screenshots/security_analysis.png",
      title: "3. Heuristic Security Analysis & Scan History",
      caption:
        "Detects 4 security warnings: SBI brand impersonation plus IP-based URL, suspicious URL keywords, and insecure HTTP connection, logged in Recent Scan History.",
      alt: "Streamlit heuristic security analysis showing SBI brand impersonation warning, three URL warnings, and Recent Scan History table",
    },
  ];

  function initLightbox() {
    const modal = document.getElementById("lightbox");
    const backdrop = document.getElementById("lightbox-backdrop");
    const imgEl = document.getElementById("lightbox-img");
    const titleEl = document.getElementById("lightbox-title");
    const captionEl = document.getElementById("lightbox-caption");
    const counterEl = document.getElementById("lightbox-counter");
    const prevBtn = document.getElementById("lightbox-prev");
    const nextBtn = document.getElementById("lightbox-next");
    const closeBtn = document.getElementById("lightbox-close");
    if (!modal || !imgEl) return;

    let currentIndex = 0;
    let lastTrigger = null;

    function render(index) {
      currentIndex = (index + SCREENSHOTS.length) % SCREENSHOTS.length;
      const item = SCREENSHOTS[currentIndex];
      imgEl.src = item.src;
      imgEl.alt = item.alt;
      titleEl.textContent = item.title;
      captionEl.textContent = item.caption;
      counterEl.textContent = `${currentIndex + 1} / ${SCREENSHOTS.length}`;
    }

    function open(index, triggerEl) {
      lastTrigger = triggerEl || null;
      render(index);
      modal.hidden = false;
      requestAnimationFrame(() => modal.classList.add("is-open"));
      document.body.style.overflow = "hidden";
      closeBtn.focus();
    }

    function close() {
      modal.classList.remove("is-open");
      document.body.style.overflow = "";
      setTimeout(() => {
        if (!modal.classList.contains("is-open")) modal.hidden = true;
      }, 220);
      if (lastTrigger) lastTrigger.focus();
    }

    document.querySelectorAll("[data-lightbox-index]").forEach((btn) => {
      btn.addEventListener("click", () => {
        open(Number(btn.dataset.lightboxIndex) || 0, btn);
      });
    });

    prevBtn.addEventListener("click", () => render(currentIndex - 1));
    nextBtn.addEventListener("click", () => render(currentIndex + 1));
    closeBtn.addEventListener("click", close);
    backdrop.addEventListener("click", close);

    document.addEventListener("keydown", (e) => {
      if (modal.hidden) return;
      if (e.key === "Escape") close();
      else if (e.key === "ArrowLeft") render(currentIndex - 1);
      else if (e.key === "ArrowRight") render(currentIndex + 1);
    });
  }

  /* ------------------------------------------------------------------------
     7. Smooth Accordions & Copy-to-Clipboard
     ------------------------------------------------------------------------ */
  function initAccordions() {
    document.querySelectorAll(".accordion-trigger").forEach((trigger) => {
      const panelId = trigger.getAttribute("aria-controls");
      const panel = document.getElementById(panelId);
      if (!panel) return;

      trigger.addEventListener("click", () => {
        const expanded = trigger.getAttribute("aria-expanded") === "true";
        trigger.setAttribute("aria-expanded", String(!expanded));
        panel.classList.toggle("is-open", !expanded);
      });
    });
  }

  function copyText(text, btn, defaultLabel) {
    const labelSpan = btn.querySelector("span");
    const useEl = btn.querySelector("use");
    const done = () => {
      btn.classList.add("is-copied");
      if (labelSpan) labelSpan.textContent = "Copied";
      if (useEl) useEl.setAttribute("href", "#icon-check");
      setTimeout(() => {
        btn.classList.remove("is-copied");
        if (labelSpan) labelSpan.textContent = defaultLabel;
        if (useEl) useEl.setAttribute("href", "#icon-copy");
      }, 1800);
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, callback) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      callback();
    } catch (_) {
      /* ignore */
    }
    ta.remove();
  }

  function initCopyButtons() {
    document.querySelectorAll(".copy-btn").forEach((btn) => {
      const targetId = btn.dataset.copyTarget;
      const target = document.getElementById(targetId);
      if (!target) return;
      btn.addEventListener("click", () => {
        copyText(target.textContent.trim(), btn, "Copy");
      });
    });
  }

  /* ------------------------------------------------------------------------
     8. Back-to-Top Smooth Scroll
     ------------------------------------------------------------------------ */
  function initBackToTop() {
    const btn = document.getElementById("back-to-top");
    if (!btn) return;

    const toggle = () => {
      btn.classList.toggle("is-visible", window.scrollY > 420);
    };
    window.addEventListener("scroll", toggle, { passive: true });
    toggle();

    btn.addEventListener("click", () => {
      window.scrollTo({
        top: 0,
        behavior: prefersReducedMotion ? "auto" : "smooth",
      });
    });
  }

  /* ------------------------------------------------------------------------
     Initialize All Modules
     ------------------------------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", () => {
    attachRipples();
    initScrollSpy();
    initMobileDrawer();
    initArchitecture();
    initPerformanceTabs();
    initLightbox();
    initAccordions();
    initCopyButtons();
    initBackToTop();
  });
})();

