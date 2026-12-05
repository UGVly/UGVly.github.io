const langToggle = document.querySelector(".lang-toggle");
const reveals = document.querySelectorAll(".reveal");
const langStorageKey = "personal-homepage-lang";
const pageTitle = document.querySelector("title");
const metaDescription = document.querySelector('meta[name="description"]');
const visitorApiUrl = "https://bsz.saop.cc/api";
const visitorElements = {
  root: document.querySelector("[data-visitor-counter]"),
  note: document.querySelector("[data-visitor-note]"),
  siteUv: document.getElementById("visitor-site-uv"),
  sitePv: document.getElementById("visitor-site-pv"),
  pagePv: document.getElementById("visitor-page-pv")
};
let activeLang = "en";
let visitorState = "loading";
let visitorStats = null;

const translations = {
  en: {
    htmlLang: "en",
    pageTitle: "Zhou Jiang",
    description:
      "Zhou Jiang — CS Ph.D. student at CUHK-Shenzhen working on generative models, preference alignment, distillation, and LLM post-training.",
    "nav.publications": "Publications",
    "nav.education": "Education",
    "nav.experience": "Experience",
    "nav.contact": "Contact",
    "hero.eyebrow": "Ph.D. Student · CUHK-Shenzhen",
    "hero.name": "Zhou Jiang",
    "hero.p1":
      "First-year CS Ph.D. student at CUHK-Shenzhen, advised by Zhen Liu and Yandong Wen. Multimodal Algorithm Intern at Alibaba Group.",
    "hero.p2":
      "Working on image/video generative models (diffusion and few-/one-step distillation), preference alignment, and LLM post-training.",
    "hero.primaryCta": "Publications",
    "hero.secondaryCta": "CV",
    "focus.title": "Interests",
    "focus.item1": "Diffusion & few-/one-step models",
    "focus.item2": "Preference alignment & control",
    "focus.item3": "Post-training for LLMs",
    "focus.item4": "Multimodal & representation learning",
    "publications.eyebrow": "Publications",
    "publications.theme1": "Generative Models & Preference Alignment",
    "publications.theme2": "Post-training for LLMs",
    "publications.theme3": "Black-Box Optimization",
    "publications.underReview": "Under Review",
    "publications.projectPage": "Project Page",
    "education.eyebrow": "Education",
    "education.item1.time": "2026 – Present",
    "education.item1.title": "CUHK-Shenzhen",
    "education.item1.meta": "Ph.D. in Computer Science · Advisor: Zhen Liu",
    "education.item2.title": "South China University of Technology",
    "education.item2.meta": "B.Eng. in CS & Technology + Finance",
    "experience.eyebrow": "Experience",
    "experience.item1.time": "Oct 2026 – Present",
    "experience.item1.title": "Alibaba Group",
    "experience.item1.meta": "Multimodal Algorithm Intern",
    "experience.item2.time": "Jul – Aug 2026",
    "experience.item2.title": "CUHK-Shenzhen",
    "experience.item2.meta": "Research Assistant · Yandong Wen, Zhen Liu",
    "experience.item3.time": "Apr 2025 – Jun 2026",
    "experience.item3.title": "Westlake University",
    "experience.item3.meta": "Research Student · Yandong Wen, Zhen Liu",
    "experience.item4.time": "Jan – Dec 2024",
    "experience.item4.title": "South China University of Technology",
    "experience.item4.meta": "Research Intern · Yue-Jiao Gong",
    "contact.eyebrow": "Contact",
    "contact.cv": "Curriculum Vitae",
    "contact.drpo": "DrPO Project Page",
    "contact.latestPaper": "DrPO (NeurIPS 2026)",
    "contact.cuhksz": "CUHK-Shenzhen",
    "footer.location": "Shenzhen",
    "visitors.title": "Live Visitor Count",
    "visitors.siteUv": "Visitors",
    "visitors.sitePv": "Site Views",
    "visitors.pagePv": "Page Views",
    "visitors.noteLoading": "...",
    "visitors.noteLive": "Live",
    "visitors.noteLocal": "Local preview",
    "visitors.noteError": "Stats offline",
    langToggle: "中文"
  },
  zh: {
    htmlLang: "zh-CN",
    pageTitle: "姜洲",
    description:
      "姜洲 — 香港中文大学（深圳）计算机科学博士生，研究方向为生成模型、少步/单步蒸馏、偏好对齐与大模型后训练。",
    "nav.publications": "论文",
    "nav.education": "教育",
    "nav.experience": "经历",
    "nav.contact": "联系",
    "hero.eyebrow": "博士生 · 香港中文大学（深圳）",
    "hero.name": "姜洲",
    "hero.p1":
      "香港中文大学（深圳）计算机科学博士生，导师为 Zhen Liu 与 Yandong Wen；现于阿里巴巴集团担任多模态算法实习生。",
    "hero.p2":
      "研究聚焦图像/视频生成模型（扩散与少步/单步蒸馏）、偏好对齐及大模型后训练。",
    "hero.primaryCta": "论文",
    "hero.secondaryCta": "简历",
    "focus.title": "研究方向",
    "focus.item1": "扩散模型与少步/单步蒸馏",
    "focus.item2": "偏好对齐与推理控制",
    "focus.item3": "大语言模型后训练",
    "focus.item4": "多模态与表征学习",
    "publications.eyebrow": "论文",
    "publications.theme1": "生成模型与偏好对齐",
    "publications.theme2": "大语言模型后训练",
    "publications.theme3": "黑盒优化",
    "publications.underReview": "审稿中",
    "publications.projectPage": "项目主页",
    "education.eyebrow": "教育",
    "education.item1.time": "2026 – 至今",
    "education.item1.title": "香港中文大学（深圳）",
    "education.item1.meta": "计算机科学博士生 · 导师：Zhen Liu",
    "education.item2.title": "华南理工大学",
    "education.item2.meta": "计算机科学与技术 + 金融学",
    "experience.eyebrow": "经历",
    "experience.item1.time": "2026.10 – 至今",
    "experience.item1.title": "阿里巴巴集团",
    "experience.item1.meta": "多模态算法实习生",
    "experience.item2.time": "2026.07 – 2026.08",
    "experience.item2.title": "香港中文大学（深圳）",
    "experience.item2.meta": "研究助理 · Yandong Wen, Zhen Liu",
    "experience.item3.time": "2025.04 – 2026.06",
    "experience.item3.title": "西湖大学",
    "experience.item3.meta": "访问研究学生 · Yandong Wen, Zhen Liu",
    "experience.item4.time": "2024.01 – 2024.12",
    "experience.item4.title": "华南理工大学",
    "experience.item4.meta": "研究实习 · Yue-Jiao Gong",
    "contact.eyebrow": "联系",
    "contact.cv": "个人简历",
    "contact.drpo": "DrPO 项目主页",
    "contact.latestPaper": "DrPO（NeurIPS 2026）",
    "contact.cuhksz": "香港中文大学（深圳）",
    "footer.location": "深圳",
    "visitors.title": "访客统计",
    "visitors.siteUv": "访客",
    "visitors.sitePv": "总访问",
    "visitors.pagePv": "本页",
    "visitors.noteLoading": "...",
    "visitors.noteLive": "实时",
    "visitors.noteLocal": "本地预览",
    "visitors.noteError": "统计离线",
    langToggle: "EN"
  }
};

function getLocale(lang) {
  return translations[lang] || translations.en;
}

function applyLanguage(lang) {
  activeLang = lang;
  const locale = getLocale(lang);
  document.documentElement.lang = locale.htmlLang;
  if (pageTitle) {
    pageTitle.textContent = locale.pageTitle;
  }
  if (metaDescription) {
    metaDescription.setAttribute("content", locale.description);
  }

  document.querySelectorAll("[data-i18n]").forEach((node) => {
    const key = node.dataset.i18n;
    if (locale[key]) {
      node.textContent = locale[key];
    }
  });

  if (langToggle) {
    langToggle.textContent = locale.langToggle;
  }
  document.body.classList.toggle("zh", lang === "zh");
  renderVisitorStats();
}

function formatVisitorNumber(value) {
  if (!Number.isFinite(value)) {
    return "--";
  }

  return new Intl.NumberFormat(activeLang === "zh" ? "zh-CN" : "en-US").format(value);
}

function setVisitorValue(node, value) {
  if (!node) {
    return;
  }

  node.textContent = formatVisitorNumber(value);
}

function renderVisitorStats() {
  if (!visitorElements.root) {
    return;
  }

  const locale = getLocale(activeLang);
  visitorElements.root.dataset.state = visitorState;

  if (visitorStats) {
    setVisitorValue(visitorElements.siteUv, visitorStats.siteUv);
    setVisitorValue(visitorElements.sitePv, visitorStats.sitePv);
    setVisitorValue(visitorElements.pagePv, visitorStats.pagePv);
  } else {
    setVisitorValue(visitorElements.siteUv, NaN);
    setVisitorValue(visitorElements.sitePv, NaN);
    setVisitorValue(visitorElements.pagePv, NaN);
  }

  if (!visitorElements.note) {
    return;
  }

  if (visitorState === "ready") {
    visitorElements.note.textContent = locale["visitors.noteLive"];
    return;
  }

  if (visitorState === "local") {
    visitorElements.note.textContent = locale["visitors.noteLocal"];
    return;
  }

  if (visitorState === "error") {
    visitorElements.note.textContent = locale["visitors.noteError"];
    return;
  }

  visitorElements.note.textContent = locale["visitors.noteLoading"];
}

function shouldTrackVisitorStats() {
  if (window.location.protocol === "file:") {
    return false;
  }

  const blockedHosts = new Set(["localhost", "127.0.0.1"]);
  return !blockedHosts.has(window.location.hostname);
}

async function loadVisitorStats() {
  if (!visitorElements.root) {
    return;
  }

  if (!shouldTrackVisitorStats()) {
    visitorState = "local";
    renderVisitorStats();
    return;
  }

  visitorState = "loading";
  renderVisitorStats();

  try {
    const response = await fetch(visitorApiUrl, {
      method: "POST",
      credentials: "include",
      headers: {
        "x-bsz-referer": window.location.href
      }
    });

    if (!response.ok) {
      throw new Error(`Visitor counter request failed with ${response.status}`);
    }

    const payload = await response.json();

    if (!payload || !payload.success || !payload.data) {
      throw new Error("Visitor counter returned an invalid payload");
    }

    visitorStats = {
      siteUv: Number(payload.data.site_uv),
      sitePv: Number(payload.data.site_pv),
      pagePv: Number(payload.data.page_pv)
    };
    visitorState = "ready";
  } catch (error) {
    console.warn("Visitor counter failed to load.", error);
    visitorState = "error";
  }

  renderVisitorStats();
}

const savedLang = localStorage.getItem(langStorageKey) || "en";
applyLanguage(savedLang);

if (langToggle) {
  langToggle.addEventListener("click", () => {
    const currentLang = localStorage.getItem(langStorageKey) || "en";
    const nextLang = currentLang === "en" ? "zh" : "en";
    applyLanguage(nextLang);
    localStorage.setItem(langStorageKey, nextLang);
  });
}

loadVisitorStats();

function revealVisibleElements() {
  const thresholdY = window.innerHeight * 0.96;
  reveals.forEach((item) => {
    if (item.classList.contains("visible")) {
      return;
    }
    const rect = item.getBoundingClientRect();
    if (rect.top <= thresholdY) {
      item.classList.add("visible");
      observer.unobserve(item);
    }
  });
}

const observer = new IntersectionObserver(
  (entries) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("visible");
        observer.unobserve(entry.target);
      }
    });
  },
  { threshold: 0.05 }
);

reveals.forEach((item) => observer.observe(item));
revealVisibleElements();
window.addEventListener("scroll", revealVisibleElements, { passive: true });
window.addEventListener("hashchange", () => requestAnimationFrame(revealVisibleElements));
