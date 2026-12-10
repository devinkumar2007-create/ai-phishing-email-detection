(() => {
  "use strict";

  const reducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)"
  ).matches;

  /* ------------------------------------------------------------------------
     1. Subtle Ripple Feedback on Interactive Buttons
     ------------------------------------------------------------------------ */
  function initRipples() {
    if (reducedMotion) return;
    document.querySelectorAll(".btn, .icon-btn").forEach((el) => {
      el.addEventListener("pointerdown", (e) => {
        const rect = el.getBoundingClientRect();
        const size = Math.max(rect.width, rect.height);
        const dot = document.createElement("span");
        dot.className = "ripple";
        dot.style.width = `${size}px`;
        dot.style.height = `${size}px`;
        dot.style.left = `${e.clientX - rect.left - size / 2}px`;
        dot.style.top = `${e.clientY - rect.top - size / 2}px`;
        el.appendChild(dot);
        dot.addEventListener("animationend", () => dot.remove(), { once: true });
      });
    });
  }

  /* ------------------------------------------------------------------------
     2. Smooth Scroll Reveal
     ------------------------------------------------------------------------ */
  function initScrollReveal() {
    const items = document.querySelectorAll(".reveal");
    if (!items.length) return;

    if (reducedMotion || !("IntersectionObserver" in window)) {
      items.forEach((el) => el.classList.add("is-visible"));
      return;
    }

    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            obs.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.08 }
    );

    items.forEach((el) => obs.observe(el));
  }

  /* ------------------------------------------------------------------------
     3. Active Navigation Scroll-Spy & Sliding Indicator
     ------------------------------------------------------------------------ */
  function initScrollSpy() {
    const nav = document.querySelector(".desktop-nav");
    const links = Array.from(document.querySelectorAll(".desktop-nav .nav-link"));
    const indicator = document.querySelector(".nav-indicator");
    if (!nav || !links.length || !indicator) return;

    const sections = links
      .map((l) => document.getElementById(l.dataset.section))
      .filter(Boolean);

    function setActive(id) {
      let current = null;
      links.forEach((l) => {
        const hit = l.dataset.section === id;
        l.classList.toggle("is-active", hit);
        if (hit) current = l;
      });

      if (current && nav.offsetParent !== null) {
        const navBox = nav.getBoundingClientRect();
        const linkBox = current.getBoundingClientRect();
        indicator.style.width = `${linkBox.width - 14}px`;
        indicator.style.transform = `translateX(${linkBox.left - navBox.left + 7}px)`;
        indicator.style.opacity = "1";
      } else {
        indicator.style.opacity = "0";
      }
    }

    const obs = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((e) => e.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio);
        if (visible.length) setActive(visible[0].target.id);
      },
      { rootMargin: "-22% 0px -58% 0px", threshold: [0.1, 0.35, 0.65] }
    );

    sections.forEach((s) => obs.observe(s));

    window.addEventListener("resize", () => {
      const active = links.find((l) => l.classList.contains("is-active"));
      if (active) setActive(active.dataset.section);
    });
  }

  /* ------------------------------------------------------------------------
     4. Mobile Slide-In Navigation Drawer
     ------------------------------------------------------------------------ */
  function initMobileDrawer() {
    const openBtn = document.getElementById("mobile-menu-open");
    const closeBtn = document.getElementById("mobile-menu-close");
    const drawer = document.getElementById("mobile-drawer");
    const backdrop = document.getElementById("drawer-backdrop");
    if (!openBtn || !closeBtn || !drawer || !backdrop) return;

    function open() {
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

    function close() {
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

    openBtn.addEventListener("click", open);
    closeBtn.addEventListener("click", close);
    backdrop.addEventListener("click", close);
    drawer.querySelectorAll(".drawer-link").forEach((l) => l.addEventListener("click", close));

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && drawer.classList.contains("is-open")) close();
    });
  }

  /* ------------------------------------------------------------------------
     5. Interactive Architecture Inspector
     ------------------------------------------------------------------------ */
  const ARCH_INFO = {
    input: {
      badge: "INPUT",
      scope: "Subject · Sender · Body",
      title: "Structured Email Ingestion",
      desc: "Captures email subject, sender address, and body text locally in the Streamlit dashboard or interactive CLI. Empty inputs short-circuit safely before model scoring.",
      facts: [
        ["Execution Mode", "100% local & offline"],
        ["Outbound Requests", "None"],
      ],
    },
    model1: {
      badge: "MODEL 1",
      scope: "SpamAssassin Corpus",
      title: "SpamAssassin TF-IDF + Logistic Regression",
      desc: "Trained on 3,000 parsed Apache SpamAssassin emails with stop-word removal disabled to preserve negation cues. Selected over Multinomial Naive Bayes.",
      facts: [
        ["Held-Out Test F1", "0.9744 (600 emails)"],
        ["False Positives", "0"],
      ],
    },
    out1: {
      badge: "SIGNAL 1",
      scope: "Independent Panel",
      title: "General Spam Signal",
      desc: "Reports Legitimate-like vs. Spam-like classification alongside Model 1's raw spam-trained score, kept strictly separate from Model 2.",
      facts: [
        ["Calibration", "Uncalibrated raw score"],
        ["Blended With Model 2", "Never"],
      ],
    },
    model2: {
      badge: "MODEL 2",
      scope: "Subject + Body Only",
      title: "MeAJOR Phishing/Malicious Detector",
      desc: "Applies placeholder-aware text normalization and evaluates the email with a TF-IDF + Logistic Regression classifier trained on TREC5 using the locked 0.6353 validation threshold from TREC6.",
      facts: [
        ["Score Interpretation", "Uncalibrated output"],
        ["Merged With Model 1", "Never"],
      ],
    },
    out2: {
      badge: "SIGNAL 2",
      scope: "Locked TREC6 Threshold",
      title: "Phishing / Malicious Classification",
      desc: "Classifies Benign vs. Phishing / Malicious at threshold 0.6353 and highlights top matched TF-IDF text features. Explicitly notes MeAJOR includes general spam/scam alongside phishing.",
      facts: [
        ["Unseen TREC7 PR-AUC", "0.9384 (43,204 emails)"],
        ["Near-Dup Sensitivity", "0.8326 F1 (-0.0004)"],
      ],
    },
    security: {
      badge: "HEURISTICS",
      scope: "Deterministic Static Rules",
      title: "Offline Security Analyzer",
      desc: "Examines RFC 2822 sender headers, configurable brand-to-domain allowlists (SBI reference configuration), and URL syntax for IP hosts, shorteners, Punycode, keywords, and insecure HTTP.",
      facts: [
        ["URL Network Access", "0 calls (text-only)"],
        ["Brand Matching", "Exact & subdomain allowlist"],
      ],
    },
    out3: {
      badge: "SIGNAL 3",
      scope: "Explainable Triage",
      title: "Actionable Risk Indicators",
      desc: "Produces separate warning counts and human-readable explanations across sender anomalies, brand impersonation mismatches, and per-URL indicators.",
      facts: [
        ["Output Role", "Decision-support signals"],
        ["Dependencies", "Independent of ML models"],
      ],
    },
    ui: {
      badge: "PRESENTATION",
      scope: "Fault-Isolated Output",
      title: "CLI & Streamlit Dashboard",
      desc: "Displays Model 1, Model 2, and Heuristic Security Analysis in three separate sections with graceful error isolation and live session scan history in Streamlit.",
      facts: [
        ["Automated Tests", "24 / 24 passing"],
        ["UI Coverage", "CLI + Streamlit AppTest"],
      ],
    },
  };

  function initArchitecture() {
    const nodes = document.querySelectorAll(".arch-node");
    const badge = document.getElementById("arch-badge");
    const scope = document.getElementById("arch-scope");
    const title = document.getElementById("arch-title");
    const desc = document.getElementById("arch-desc");
    const facts = document.getElementById("arch-facts");
    if (!nodes.length || !badge) return;

    function select(node) {
      const info = ARCH_INFO[node.dataset.node];
      if (!info) return;
      nodes.forEach((n) => n.classList.remove("is-selected"));
      node.classList.add("is-selected");
      badge.textContent = info.badge;
      scope.textContent = info.scope;
      title.textContent = info.title;
      desc.textContent = info.desc;
      facts.innerHTML = "";
      info.facts.forEach(([k, v]) => {
        const row = document.createElement("div");
        const s = document.createElement("span");
        s.textContent = k;
        const b = document.createElement("strong");
        b.textContent = v;
        row.append(s, b);
        facts.appendChild(row);
      });
    }

    nodes.forEach((n) => {
      n.addEventListener("click", () => select(n));
      n.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          select(n);
        }
      });
    });
  }

  /* ------------------------------------------------------------------------
     6. Interactive Dashboard Preview Switcher & Lightbox
     ------------------------------------------------------------------------ */
  const SHOTS = [
    {
      src: "screenshots/dashboard_overview.png",
      title: "1. Landing View & Dual-Model Sidebar",
      caption:
        "Sidebar displays verified Model 1 (F1 0.9744), Model 2 (TREC7 F1 0.8330, PR-AUC 0.9384, threshold 0.6353), and live session scan counter.",
      alt: "Streamlit dashboard landing view displaying Model 1 and Model 2 sidebar metrics",
    },
    {
      src: "screenshots/suspicious_analysis.png",
      title: "2. Independent ML Results",
      caption:
        "Separate Spam-like (72.41%) and Phishing / Malicious (0.9710 vs. locked 0.6353 threshold) panels with matched features and uncalibrated score disclaimers.",
      alt: "Streamlit results showing Model 1 SpamAssassin and Model 2 MeAJOR outputs independently",
    },
    {
      src: "screenshots/security_analysis.png",
      title: "3. Heuristic Warnings & Scan History",
      caption:
        "Flags 4 security warnings — SBI brand impersonation plus IP-based URL, suspicious keywords, and insecure HTTP — tracked in Recent Scan History.",
      alt: "Streamlit heuristic security analysis showing SBI brand impersonation alert, three URL warnings, and Recent Scan History",
    },
  ];

  function initPreviewAndLightbox() {
    const mainImg = document.getElementById("preview-main-img");
    const previewTitle = document.getElementById("preview-title");
    const previewZoomBtn = document.getElementById("preview-zoom-btn");
    const previewImgTrigger = document.getElementById("preview-img-trigger");
    const railCards = document.querySelectorAll("[data-preview-index]");

    const modal = document.getElementById("lightbox");
    const backdrop = document.getElementById("lightbox-backdrop");
    const lbImg = document.getElementById("lightbox-img");
    const lbTitle = document.getElementById("lightbox-title");
    const lbCaption = document.getElementById("lightbox-caption");
    const lbCounter = document.getElementById("lightbox-counter");
    const lbPrev = document.getElementById("lightbox-prev");
    const lbNext = document.getElementById("lightbox-next");
    const lbClose = document.getElementById("lightbox-close");

    let activePreview = 0;
    let lbIndex = 0;
    let lastTrigger = null;

    function setPreview(idx) {
      activePreview = (idx + SHOTS.length) % SHOTS.length;
      const item = SHOTS[activePreview];
      if (mainImg) {
        mainImg.src = item.src;
        mainImg.alt = item.alt;
      }
      if (previewTitle) previewTitle.textContent = item.title;
      railCards.forEach((c) => {
        const hit = Number(c.dataset.previewIndex) === activePreview;
        c.classList.toggle("is-active", hit);
        c.setAttribute("aria-selected", String(hit));
      });
    }

    railCards.forEach((c) => {
      c.addEventListener("click", () => setPreview(Number(c.dataset.previewIndex) || 0));
    });

    function renderLightbox(idx) {
      lbIndex = (idx + SHOTS.length) % SHOTS.length;
      const item = SHOTS[lbIndex];
      lbImg.src = item.src;
      lbImg.alt = item.alt;
      lbTitle.textContent = item.title;
      lbCaption.textContent = item.caption;
      lbCounter.textContent = `${lbIndex + 1} / ${SHOTS.length}`;
    }

    function openLightbox(idx, trigger) {
      if (!modal) return;
      lastTrigger = trigger || null;
      renderLightbox(idx);
      modal.hidden = false;
      requestAnimationFrame(() => modal.classList.add("is-open"));
      document.body.style.overflow = "hidden";
      lbClose.focus();
    }

    function closeLightbox() {
      if (!modal) return;
      modal.classList.remove("is-open");
      document.body.style.overflow = "";
      setTimeout(() => {
        if (!modal.classList.contains("is-open")) modal.hidden = true;
      }, 200);
      if (lastTrigger) lastTrigger.focus();
    }

    document.querySelectorAll("[data-lightbox-index]").forEach((btn) => {
      btn.addEventListener("click", () => {
        openLightbox(Number(btn.dataset.lightboxIndex) || 0, btn);
      });
    });

    if (previewZoomBtn) {
      previewZoomBtn.addEventListener("click", () => openLightbox(activePreview, previewZoomBtn));
    }
    if (previewImgTrigger) {
      previewImgTrigger.addEventListener("click", () => openLightbox(activePreview, previewImgTrigger));
    }
    if (lbPrev) lbPrev.addEventListener("click", () => renderLightbox(lbIndex - 1));
    if (lbNext) lbNext.addEventListener("click", () => renderLightbox(lbIndex + 1));
    if (lbClose) lbClose.addEventListener("click", closeLightbox);
    if (backdrop) backdrop.addEventListener("click", closeLightbox);

    document.addEventListener("keydown", (e) => {
      if (!modal || modal.hidden) return;
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft") renderLightbox(lbIndex - 1);
      else if (e.key === "ArrowRight") renderLightbox(lbIndex + 1);
    });
  }

  /* ------------------------------------------------------------------------
     7. Model Performance Tabs
     ------------------------------------------------------------------------ */
  function initPerfTabs() {
    const tabs = document.querySelectorAll("[data-perf-tab]");
    const p2 = document.getElementById("perf-model2");
    const p1 = document.getElementById("perf-model1");
    if (!tabs.length || !p2 || !p1) return;

    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.dataset.perfTab;
        tabs.forEach((t) => {
          const hit = t === tab;
          t.classList.toggle("is-active", hit);
          t.setAttribute("aria-selected", String(hit));
        });
        p2.hidden = target !== "model2";
        p1.hidden = target !== "model1";
      });
    });
  }

  /* ------------------------------------------------------------------------
     8. Back to Top
     ------------------------------------------------------------------------ */
  function initBackToTop() {
    const btn = document.getElementById("back-to-top");
    if (!btn) return;
    const onScroll = () => btn.classList.toggle("is-visible", window.scrollY > 360);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
    btn.addEventListener("click", () => {
      window.scrollTo({ top: 0, behavior: reducedMotion ? "auto" : "smooth" });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initRipples();
    initScrollReveal();
    initScrollSpy();
    initMobileDrawer();
    initArchitecture();
    initPreviewAndLightbox();
    initPerfTabs();
    initBackToTop();
  });
})();
