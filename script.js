// TinyRL landing page JS
(function(){
  'use strict';
  
  const nav = document.querySelector('.main-nav');
  const navToggle = document.getElementById('navToggle');
  const navOverlay = document.getElementById('navOverlay');
  const root = document.documentElement;
  const header = document.querySelector('.site-header');

  // Early exit if critical elements are missing
  if (!nav || !header) {
    console.warn('TinyRL: Required DOM elements not found');
    return;
  }

  // Detect touch device
  const isTouchDevice = ('ontouchstart' in window) || (navigator.maxTouchPoints > 0);
  if (isTouchDevice) document.body.classList.add('touch-device');

  // Check for reduced motion preference
  const prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Compute header height to size the mobile off-canvas menu accurately
  function updateHeaderHeight(){
    const h = Math.ceil(header.getBoundingClientRect().height);
    root.style.setProperty('--header-h', h + 'px');
  }
  updateHeaderHeight();
  
  // Debounced resize handler
  let resizeTimeout;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimeout);
    resizeTimeout = setTimeout(() => {
      requestAnimationFrame(updateHeaderHeight);
      // Close mobile nav on resize to desktop
      if (window.innerWidth > 768 && nav.classList.contains('open')) {
        closeNav();
      }
    }, 100);
  }, { passive: true });

  // Add a subtle scrolled state to the header & hide scroll indicator
  const scrollIndicator = document.querySelector('.scroll-indicator');
  function onScroll(){
    if(!header) return;
    header.classList.toggle('is-scrolled', window.scrollY > 4);
    // Hide scroll indicator after scrolling
    if (scrollIndicator) {
      scrollIndicator.style.opacity = window.scrollY > 50 ? '0' : '';
      scrollIndicator.style.pointerEvents = window.scrollY > 50 ? 'none' : '';
    }
  }
  window.addEventListener('scroll', onScroll, { passive:true });
  onScroll();

  // Nav open/close helpers
  function openNav() {
    nav.classList.add('open');
    navToggle.setAttribute('aria-expanded', 'true');
    document.body.classList.add('no-scroll');
    if (navOverlay) {
      navOverlay.classList.add('active');
      navOverlay.setAttribute('aria-hidden', 'false');
    }
    // Focus first link for accessibility
    setTimeout(() => {
      const firstLink = nav.querySelector('a');
      if (firstLink) firstLink.focus();
    }, 100);
  }

  function closeNav() {
    nav.classList.remove('open');
    navToggle.setAttribute('aria-expanded', 'false');
    document.body.classList.remove('no-scroll');
    if (navOverlay) {
      navOverlay.classList.remove('active');
      navOverlay.setAttribute('aria-hidden', 'true');
    }
  }

  // Mobile nav toggle
  if (navToggle) {
    navToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      if (nav.classList.contains('open')) {
        closeNav();
      } else {
        openNav();
      }
    });
  }

  // Close nav when clicking overlay
  if (navOverlay) {
    navOverlay.addEventListener('click', closeNav);
  }

  // Close nav when clicking outside (mobile)
  document.addEventListener('click', (e) => {
    if (nav.classList.contains('open') && !nav.contains(e.target) && e.target !== navToggle) {
      closeNav();
    }
  });

  // Touch swipe to close nav
  let touchStartX = 0;
  nav.addEventListener('touchstart', (e) => {
    touchStartX = e.touches[0].clientX;
  }, { passive: true });

  nav.addEventListener('touchend', (e) => {
    const touchEndX = e.changedTouches[0].clientX;
    const swipeDistance = touchEndX - touchStartX;
    // Swipe right to close (since nav comes from right)
    if (swipeDistance > 50 && nav.classList.contains('open')) {
      closeNav();
    }
  }, { passive: true });

  // Enhanced copy code feature
  document.querySelectorAll('pre code').forEach((block, index) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.setAttribute('aria-label','Copy code snippet');
    btn.textContent = 'Copy';
    btn.className = 'copy-btn';
    Object.assign(btn.style, {
      position:'absolute', 
      top:'8px', 
      right:'8px', 
      fontSize:'11px', 
      padding: isTouchDevice ? '8px 12px' : '4px 8px', 
      borderRadius:'4px', 
      border:'1px solid var(--border)', 
      background:'var(--surface)', 
      color:'var(--text-dim)', 
      cursor:'pointer',
      opacity: isTouchDevice ? '0.9' : '0',
      transition:'var(--transition)',
      zIndex:'10',
      fontWeight:'500',
      touchAction: 'manipulation'
    });
    
    const pre = block.parentElement;
    pre.style.position = 'relative';
    pre.appendChild(btn);
    
    // Show/hide copy button on hover (non-touch devices only)
    if (!isTouchDevice) {
      pre.addEventListener('mouseenter', () => {
        btn.style.opacity = '1';
        btn.style.transform = 'scale(1)';
      });
      pre.addEventListener('mouseleave', () => {
        btn.style.opacity = '0';
        btn.style.transform = 'scale(0.9)';
      });
      
      // Copy button hover effect
      btn.addEventListener('mouseenter', () => {
        btn.style.background = 'var(--accent)';
        btn.style.color = 'white';
        btn.style.borderColor = 'var(--accent)';
      });
      btn.addEventListener('mouseleave', () => {
        if (btn.textContent === 'Copy') {
          btn.style.background = 'var(--surface)';
          btn.style.color = 'var(--text-dim)';
          btn.style.borderColor = 'var(--border)';
        }
      });
    }
    
    btn.addEventListener('click', async (e) => {
      e.stopPropagation();
      try {
        await navigator.clipboard.writeText(block.textContent);
        const original = btn.textContent;
        btn.textContent = '✓ Copied';
        btn.style.color = 'var(--accent)';
        btn.style.background = 'rgba(20,203,168,.15)';
        btn.style.borderColor = 'var(--accent)';
        setTimeout(()=>{ 
          btn.textContent = original; 
          if (!isTouchDevice) {
            btn.style.color = 'var(--text-dim)';
            btn.style.background = 'var(--surface)';
            btn.style.borderColor = 'var(--border)';
          } else {
            btn.style.color = 'var(--text-dim)';
            btn.style.background = 'var(--surface)';
            btn.style.borderColor = 'var(--border)';
          }
        }, 1800);
      } catch (err) {
        console.warn('Failed to copy code:', err);
        btn.textContent = 'Failed';
        setTimeout(() => btn.textContent = 'Copy', 1400);
      }
    });
  });

  // Intersection Observer for scroll animations
  if('IntersectionObserver' in window && !prefersReducedMotion) {
    const observerOptions = {
      threshold: 0.1,
      rootMargin: '0px 0px -50px 0px'
    };
    
    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if(entry.isIntersecting) {
          entry.target.style.opacity = '1';
          entry.target.style.transform = 'translateY(0)';
          observer.unobserve(entry.target);
        }
      });
    }, observerOptions);
    
    // Observe elements that should animate in
    document.querySelectorAll('.feature-card, .example-item, .qs-block').forEach(el => {
      el.style.opacity = '0';
      el.style.transform = 'translateY(20px)';
      el.style.transition = 'opacity 0.6s ease-out, transform 0.6s ease-out';
      observer.observe(el);
    });
  }

  // Smooth scroll for anchor links
  document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
      const href = this.getAttribute('href');
      // Skip if it's just "#"
      if (href === '#') return;
      
      e.preventDefault();
      const target = document.querySelector(href);
      if(target) {
        // Calculate offset for sticky header
        const headerOffset = header ? header.offsetHeight + 20 : 80;
        const elementPosition = target.getBoundingClientRect().top;
        const offsetPosition = elementPosition + window.pageYOffset - headerOffset;

        window.scrollTo({
          top: offsetPosition,
          behavior: 'smooth'
        });
        
        // Close mobile nav if open
        if(nav.classList.contains('open')) {
          closeNav();
        }
        
        // Update URL without jumping
        history.pushState(null, '', href);
      }
    });
  });

  // Active nav link highlight on scroll
  const sections = Array.from(document.querySelectorAll('main section[id]'));
  const navLinks = Array.from(document.querySelectorAll('.main-nav a[href^="#"]'));
  
  let scrollTimeout;
  function setActive() {
    clearTimeout(scrollTimeout);
    scrollTimeout = setTimeout(() => {
      const scrollPos = window.scrollY + 150; // offset for sticky header
      let currentId = '';
      
      // Check if at bottom of page
      if ((window.innerHeight + window.scrollY) >= document.body.offsetHeight - 100) {
        currentId = sections[sections.length - 1]?.id || '';
      } else {
        for(const sec of sections) {
          if(scrollPos >= sec.offsetTop && scrollPos < sec.offsetTop + sec.offsetHeight) {
            currentId = sec.id; 
            break;
          }
        }
      }
      
      navLinks.forEach(link => {
        const isActive = link.getAttribute('href') === '#' + currentId;
        link.classList.toggle('active', isActive);
        if (isActive) link.setAttribute('aria-current', 'true');
        else link.removeAttribute('aria-current');
      });
    }, 10);
  }
  window.addEventListener('scroll', setActive, { passive:true });
  setActive();

  // Keyboard accessibility: close nav on focus outside
  document.addEventListener('focusin', e => {
    if(nav.classList.contains('open') && !nav.contains(e.target) && e.target !== navToggle){
      closeNav();
    }
  });
  
  // Close mobile nav on escape key
  document.addEventListener('keydown', e => {
    if(e.key === 'Escape' && nav.classList.contains('open')) {
      closeNav();
      navToggle.focus();
    }
  });

  // Performance: Preload critical page resources on hover
  const prefetchedUrls = new Set();
  document.querySelectorAll('a[href]').forEach(link => {
    link.addEventListener('mouseenter', function() {
      if(this.hostname === window.location.hostname && !prefetchedUrls.has(this.href)) {
        prefetchedUrls.add(this.href);
        const prefetch = document.createElement('link');
        prefetch.rel = 'prefetch';
        prefetch.href = this.href;
        document.head.appendChild(prefetch);
      }
    }, { once: true });
  });

  // Defer expensive operations to idle time
  if(window.requestIdleCallback) {
    requestIdleCallback(() => {
      // Placeholder for future enhancements like syntax highlighting
    }, { timeout: 1500 });
  }
  
})();
