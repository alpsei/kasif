(() => {
  "use strict";

  const RELEASE_TAG = "v0.2.1";
  const RELEASE_API_URL = `https://api.github.com/repos/alpsei/kasif/releases/tags/${RELEASE_TAG}`;

  const SCREENS = {
    chat: {
      title: "Katı RAG Sohbet",
      src: "./assets/chat-rag.png",
      alt: "Kâşif masaüstü uygulaması: Katı RAG aktifken Türkçe belge sohbeti, sayfa numaralı kaynaklar ve anlık token karşılaştırması",
      caption:
        "Katı RAG aktifken yalnızca ilgili belge parçaları modele gönderilir; her yanıtta sayfa numaralı kaynaklar ve anlık token tasarrufu gösterilir.",
    },
    vision: {
      title: "Görsel Arama (Gözcü-Bilge)",
      src: "./assets/image-search.png",
      alt: "Kâşif hibrit görsel arama ekranı: Gözcü-Bilge v2, RapidOCR ve SQLite FTS5 ile PDF slaytları ve görsellerde Türkçe arama",
      caption:
        "PDF içindeki diyagramlar ve klasörlerdeki görseller Türkçe doğal dil ve hibrit OCR puanlamasıyla anında bulunur.",
    },
    models: {
      title: "Model Kurulumu",
      src: "./assets/model-setup.png",
      alt: "Kâşif ilk açılış model kurulumu ekranı: BİLGE metin modeli, SigLIP ve Gözcü-Bilge v2 yönetimi",
      caption:
        "İlk açılışta eksik modeller otomatik algılanır; mevcut yerel klasörü gösterebilir veya doğrudan indirebilirsiniz.",
    },
    settings: {
      title: "Ayarlar ve Sağlayıcılar",
      src: "./assets/settings.png",
      alt: "Kâşif ayarlar penceresi: Ollama ve OpenAI uyumlu yerel API, düşünme modu kontrolü, dinamik RAG eşiği ve CLI sağlayıcıları",
      caption:
        "Ollama/OpenAI uyumlu yerel API, düşünme modu, dinamik RAG eşiği ve Claude/Agy/Codex CLI ayarları tek pencerede yönetilir.",
    },
  };

  /* 1. Mobil menü açma/kapama */
  const menuToggle = document.querySelector(".menu-toggle");
  const mobileMenu = document.getElementById("mobil-menu");

  if (menuToggle && mobileMenu) {
    const closeMenu = () => {
      mobileMenu.hidden = true;
      menuToggle.setAttribute("aria-expanded", "false");
      menuToggle.setAttribute("aria-label", "Menüyü aç");
    };

    menuToggle.addEventListener("click", () => {
      const isOpen = !mobileMenu.hidden;
      if (isOpen) {
        closeMenu();
      } else {
        mobileMenu.hidden = false;
        menuToggle.setAttribute("aria-expanded", "true");
        menuToggle.setAttribute("aria-label", "Menüyü kapat");
      }
    });

    mobileMenu.querySelectorAll("a").forEach((link) => {
      link.addEventListener("click", closeMenu);
    });
  }

  /* 2. Ekran görüntüsü sekmeleri ve büyütme önizlemesi */
  const tabs = Array.from(document.querySelectorAll("[data-screen]"));
  const showcaseImage = document.getElementById("showcase-image");
  const showcaseCaption = document.getElementById("showcase-caption");
  const showcasePanel = document.getElementById("panel-showcase");
  const zoomTrigger = document.getElementById("zoom-trigger");
  const lightbox = document.getElementById("lightbox");
  const lightboxImage = document.getElementById("lightbox-image");
  const lightboxTitle = document.getElementById("lightbox-title");

  let activeKey = "chat";

  const selectScreen = (key) => {
    const item = SCREENS[key];
    if (!item || !showcaseImage || !showcaseCaption) return;
    activeKey = key;

    showcaseImage.src = item.src;
    showcaseImage.alt = item.alt;
    showcaseCaption.textContent = item.caption;

    tabs.forEach((btn) => {
      const selected = btn.dataset.screen === key;
      btn.classList.toggle("is-active", selected);
      btn.setAttribute("aria-selected", String(selected));
      if (selected && showcasePanel) {
        showcasePanel.setAttribute("aria-labelledby", btn.id);
      }
    });
  };

  tabs.forEach((btn, index) => {
    btn.addEventListener("click", () => selectScreen(btn.dataset.screen));
    btn.addEventListener("keydown", (event) => {
      if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
      event.preventDefault();
      const nextIndex =
        event.key === "ArrowRight"
          ? (index + 1) % tabs.length
          : (index - 1 + tabs.length) % tabs.length;
      const nextTab = tabs[nextIndex];
      selectScreen(nextTab.dataset.screen);
      nextTab.focus();
    });
  });

  let lastFocusElement = null;

  const openLightbox = () => {
    const item = SCREENS[activeKey];
    if (!lightbox || !lightboxImage || !lightboxTitle || !item) return;
    lastFocusElement = document.activeElement;
    lightboxImage.src = item.src;
    lightboxImage.alt = item.alt;
    lightboxTitle.textContent = item.title;
    lightbox.hidden = false;
    document.body.style.overflow = "hidden";
    const closeBtn = lightbox.querySelector(".lightbox-close");
    if (closeBtn instanceof HTMLElement) closeBtn.focus();
  };

  const closeLightbox = () => {
    if (!lightbox || lightbox.hidden) return;
    lightbox.hidden = true;
    document.body.style.overflow = "";
    if (lastFocusElement instanceof HTMLElement) {
      lastFocusElement.focus();
      lastFocusElement = null;
    }
  };

  if (zoomTrigger) {
    zoomTrigger.addEventListener("click", openLightbox);
  }
  if (showcaseImage) {
    showcaseImage.addEventListener("click", openLightbox);
  }
  if (lightbox) {
    lightbox.querySelectorAll("[data-close-lightbox]").forEach((el) => {
      el.addEventListener("click", closeLightbox);
    });
    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        closeLightbox();
      }
    });
  }

  /* 3. GitHub Releases v0.2.1 .exe / .msi doğrudan indirme bağlantısı yükseltmesi
     (Yayın varlıkları erişilebilirse doğrudan indirme URL'sine bağlar; aksi halde
      güvenli şekilde GitHub Releases v0.2.1 sayfasına yönlendirir.) */
  const resolveReleaseAssets = async () => {
    if (window.location.protocol === "file:") return;
    try {
      const response = await fetch(RELEASE_API_URL, {
        headers: { Accept: "application/vnd.github+json" },
      });
      if (!response.ok) return;
      const release = await response.json();
      if (!Array.isArray(release.assets)) return;

      const exeAsset = release.assets.find((a) => /\.exe$/i.test(a.name || ""));
      const msiAsset = release.assets.find((a) => /\.msi$/i.test(a.name || ""));

      if (exeAsset?.browser_download_url) {
        document.querySelectorAll('[data-release-asset="exe"]').forEach((el) => {
          el.href = exeAsset.browser_download_url;
        });
      }
      if (msiAsset?.browser_download_url) {
        document.querySelectorAll('[data-release-asset="msi"]').forEach((el) => {
          el.href = msiAsset.browser_download_url;
        });
      }
    } catch {
      // Ağ kapalıysa veya hız sınırına takılırsa HTML içindeki güvenli v0.2.1 bağlantısı korunur.
    }
  };

  resolveReleaseAssets();
})();
