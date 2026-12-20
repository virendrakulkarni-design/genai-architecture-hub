/**
 * GenAI Architecture Hub - Client Application
 * Expansive Responsive Layout Engine:
 * - Desktop: Sticky Left Sidebar Index + Wide Responsive Reader Pane (95% width utilization)
 * - Tablet/Mobile: Responsive single column with quick-jump pills & sticky toolbar
 * - Instant sidebar search filter
 * - Keyboard navigation (Left/Right Arrow)
 * - Dynamic Mermaid compilation
 */

let allPosts = [];
let currentIndex = 0;

document.addEventListener('DOMContentLoaded', async () => {
  // 1. Initialize Mermaid configuration
  mermaid.initialize({
    startOnLoad: false,
    theme: document.body.classList.contains('light-theme') ? 'default' : 'dark',
    themeVariables: {
      fontFamily: 'Inter, -apple-system, sans-serif',
      fontSize: '13.5px',
      primaryColor: '#0f172a',
      primaryTextColor: '#f8fafc',
      primaryBorderColor: '#10b981',
      lineColor: '#64748b'
    },
    securityLevel: 'loose'
  });

  // 2. Setup Theme
  initTheme();

  // 3. Load Posts Data
  await loadPosts();

  // 3b. Ingest any Draft from URL query/hash or local storage
  handleDrafts();

  if (!allPosts || allPosts.length === 0) {
    document.getElementById('single-post-container').innerHTML = `<div class="empty-state">No dispatches available.</div>`;
    return;
  }

  // 4. Determine initial post from URL hash (e.g. #post-3)
  const hash = window.location.hash.replace('#', '');
  if (!hash.startsWith('draft=')) {
    const hashIndex = allPosts.findIndex(p => p.id === hash);
    if (hashIndex !== -1) {
      currentIndex = hashIndex;
    }
  }

  // 5. Initialize Navigation & Controls
  updateDraftFilterVisibility();
  renderSidebarList(allPosts);
  renderMobilePills();
  initDropdown();
  initToolbarButtons();
  initBottomCards();
  initKeyboardNav();
  initSidebarSearch();

  // 6. Display active post
  showPost(currentIndex, false);

  // 7. Track Hub Visitor Telemetry
  initVisitorTracking();
});

/**
 * Load Posts from window.POSTS_DATA or fetch('data/posts.json')
 */
async function loadPosts() {
  if (window.POSTS_DATA && Array.isArray(window.POSTS_DATA)) {
    allPosts = window.POSTS_DATA;
    return;
  }

  try {
    const res = await fetch('data/posts.json');
    if (res.ok) {
      allPosts = await res.json();
    }
  } catch (err) {
    console.warn("Could not fetch data/posts.json, relying on inline data if available", err);
  }
}

/**
 * Handle incoming drafts via URL query/hash or local storage
 */
function handleDrafts() {
  let draftJsonStr = null;
  const urlParams = new URLSearchParams(window.location.search);
  if (urlParams.get('draft')) {
    draftJsonStr = urlParams.get('draft');
  } else if (window.location.hash.startsWith('#draft=')) {
    draftJsonStr = window.location.hash.slice(7);
  }

  if (draftJsonStr) {
    try {
      let draftObj = null;
      try {
        draftObj = JSON.parse(decodeURIComponent(draftJsonStr));
      } catch {
        draftObj = JSON.parse(atob(draftJsonStr));
      }

      if (draftObj && (draftObj.title || draftObj.id)) {
        draftObj.draft = true;
        draftObj.level = draftObj.level || 'Advanced';
        draftObj.levelClass = 'level-draft';
        draftObj.id = draftObj.id || 'draft-review';
        draftObj.publishedAt = draftObj.publishedAt || 'Draft (Under Review)';

        saveDraftToLocal(draftObj);

        allPosts = allPosts.filter(p => p.id !== draftObj.id);
        allPosts.unshift(draftObj);
        currentIndex = 0;
        return;
      }
    } catch (e) {
      console.warn('Failed to parse draft from URL:', e);
    }
  }

  loadDraftsFromLocal();
}

function saveDraftToLocal(draft) {
  try {
    let drafts = JSON.parse(localStorage.getItem('genai_hub_drafts') || '[]');
    drafts = drafts.filter(d => d.id !== draft.id && d.title !== draft.title);
    drafts.unshift(draft);
    localStorage.setItem('genai_hub_drafts', JSON.stringify(drafts.slice(0, 10)));
  } catch {}
}

function loadDraftsFromLocal() {
  try {
    const drafts = JSON.parse(localStorage.getItem('genai_hub_drafts') || '[]');
    if (Array.isArray(drafts) && drafts.length > 0) {
      drafts.forEach(d => {
        d.draft = true;
        d.levelClass = 'level-draft';
        if (!allPosts.some(p => p.id === d.id)) {
          allPosts.unshift(d);
        }
      });
    }
  } catch {}
}

function updateDraftFilterVisibility() {
  const draftBtn = document.querySelector('.difficulty-filter-btn.diff-draft');
  if (draftBtn) {
    const hasDrafts = allPosts.some(p => p.draft);
    draftBtn.style.display = hasDrafts ? 'inline-block' : 'none';
  }
}

function copyPostJSON(postId) {
  const post = allPosts.find(p => p.id === postId) || allPosts[currentIndex];
  if (!post) return;
  const jsonStr = JSON.stringify(post, null, 2);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(jsonStr).then(() => {
      showToast('Draft JSON copied to clipboard!');
    }).catch(() => {
      prompt('Copy Post JSON:', jsonStr);
    });
  } else {
    prompt('Copy Post JSON:', jsonStr);
  }
}

function showToast(msg) {
  const toast = document.getElementById('toast');
  if (!toast) return;
  toast.textContent = msg;
  toast.classList.add('show');
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => {
    toast.classList.remove('show');
  }, 3200);
}

function openAddArticleModal() {
  const modal = document.getElementById('addArticleModal');
  if (modal) {
    modal.style.display = 'flex';
    document.getElementById('manualTitle')?.focus();
  }
}

function closeAddArticleModal() {
  const modal = document.getElementById('addArticleModal');
  if (modal) modal.style.display = 'none';
}

function submitManualArticle(openPublishAfter) {
  const form = document.getElementById('addArticleForm');
  const titleEl = document.getElementById('manualTitle');
  const leadEl = document.getElementById('manualLead');
  const title = (titleEl?.value || '').trim();
  const lead = (leadEl?.value || '').trim();

  if (!title || !lead) {
    form?.reportValidity();
    return;
  }

  const level = document.getElementById('manualLevel')?.value || 'Medium';
  const readTime = (document.getElementById('manualReadTime')?.value || '').trim() || '8 min read';
  const audience = (document.getElementById('manualAudience')?.value || '').trim() || 'Enterprise GenAI Systems Engineers and Architects';
  const statsType = document.getElementById('manualStatsType')?.value || 'info';
  const statsTitle = (document.getElementById('manualStatsTitle')?.value || '').trim() || 'Key Production Metrics:';
  const statsRaw = (document.getElementById('manualStatsItems')?.value || '').trim();
  const statsItems = statsRaw ? statsRaw.split('\n').map(s => s.trim()).filter(Boolean) : [lead];
  const mentalTitle = (document.getElementById('manualMentalTitle')?.value || '').trim() || '1. The 60-Second Mental Model';
  const mentalText = ((document.getElementById('manualMentalText')?.value || '').trim() || lead).replace(/\n/g, '<br>');
  const diagram = (document.getElementById('manualDiagram')?.value || '').trim() ||
    `graph LR\n    Input["Input"] --> Core["${title.replace(/"/g, "'").slice(0, 48)}"]\n    Core --> Output["Production Output"]\n    style Core fill:#1e3a8a,stroke:#60a5fa,color:#fff`;
  const diagramCaption = (document.getElementById('manualDiagramCaption')?.value || '').trim() || `Figure: ${title}`;
  const codeTitle = (document.getElementById('manualCodeTitle')?.value || '').trim() || 'example.py';
  const codeContent = (document.getElementById('manualCode')?.value || '').trim() || `# Reference implementation for ${title}\ndef run(input_data):\n    return input_data`;
  const takeawaysRaw = (document.getElementById('manualTakeaways')?.value || '').trim();
  const takeawayItems = takeawaysRaw ? takeawaysRaw.split('\n').map(s => s.trim()).filter(Boolean) : [lead];
  const badge = (document.getElementById('manualBadge')?.value || '').trim() || 'Measure latency, memory, and quality before rolling out to production.';

  const draftId = `draft-${Date.now()}`;
  const newDraft = {
    id: draftId,
    draft: true,
    topic: title,
    level,
    levelClass: `level-${level.toLowerCase()}`,
    readTime,
    audience,
    title,
    lead,
    stats: { type: statsType, title: statsTitle, items: statsItems },
    mentalModel: { title: mentalTitle, text: mentalText },
    diagram,
    diagramCaption,
    codeTitle,
    codeContent,
    takeaway: { title: 'Key Takeaways', items: takeawayItems, badge },
    publishedAt: 'DRAFT'
  };

  try {
    const drafts = JSON.parse(localStorage.getItem('genai_hub_drafts') || '[]');
    drafts.push(newDraft);
    localStorage.setItem('genai_hub_drafts', JSON.stringify(drafts));
  } catch {}

  allPosts.push(newDraft);
  currentIndex = allPosts.length - 1;

  updateDraftFilterVisibility();
  const dropdown = document.getElementById('postDropdown');
  if (dropdown) {
    dropdown.innerHTML = allPosts.map((p, idx) =>
      `<option value="${idx}">#${idx + 1} [${escapeHtml(p.level || 'Medium')}]: ${escapeHtml(p.title)}</option>`
    ).join('');
  }
  filterSidebar();
  renderMobilePills();
  showPost(currentIndex, true);

  form?.reset();
  closeAddArticleModal();
  showToast('Saved manual article as draft');

  if (openPublishAfter) {
    openPublishModal(draftId);
  }
}

let currentPublishPostId = null;

function openPublishModal(postId) {
  currentPublishPostId = postId || (allPosts[currentIndex]?.id);
  const post = allPosts.find(p => p.id === currentPublishPostId) || allPosts[currentIndex];
  if (!post) return;

  const modal = document.getElementById('publishModal');
  const titleEl = document.getElementById('publishModalPostTitle');
  const cliCode = document.getElementById('cliCommandCode');
  const tokenInput = document.getElementById('githubTokenInput');
  const statusMsg = document.getElementById('publishStatusMsg');

  if (titleEl) {
    titleEl.innerHTML = `Dispatch: <strong style="color:var(--text-primary)">${escapeHtml(post.title)}</strong>`;
  }
  if (cliCode) {
    const cleanPost = { ...post };
    delete cleanPost.draft;
    cliCode.textContent = `python scripts/publish_draft.py --json '${JSON.stringify(cleanPost).replace(/'/g, "'\\''")}'`;
  }
  if (tokenInput) {
    tokenInput.value = localStorage.getItem('genai_hub_github_token') || '';
  }
  if (statusMsg) {
    statusMsg.style.display = 'none';
    statusMsg.textContent = '';
  }
  if (modal) {
    modal.style.display = 'flex';
  }
}

function closePublishModal() {
  const modal = document.getElementById('publishModal');
  if (modal) modal.style.display = 'none';
}

async function executePublishToGitHub() {
  const post = allPosts.find(p => p.id === currentPublishPostId) || allPosts[currentIndex];
  if (!post) return;

  const tokenInput = document.getElementById('githubTokenInput');
  const token = (tokenInput?.value || '').trim();
  const statusMsg = document.getElementById('publishStatusMsg');
  const btn = document.getElementById('btnCommitToGithub');

  if (!token) {
    if (statusMsg) {
      statusMsg.style.display = 'block';
      statusMsg.style.color = '#f87171';
      statusMsg.textContent = 'Please enter a GitHub Personal Access Token with repo scope.';
    }
    tokenInput?.focus();
    return;
  }

  try {
    localStorage.setItem('genai_hub_github_token', token);
  } catch {}

  if (statusMsg) {
    statusMsg.style.display = 'block';
    statusMsg.style.color = '#38bdf8';
    statusMsg.innerHTML = '<span class="draft-pulse-dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#38bdf8;margin-right:6px"></span>Connecting to GitHub API (virendrakulkarni-design/genai-architecture-hub)...';
  }
  if (btn) btn.disabled = true;

  try {
    const repo = 'virendrakulkarni-design/genai-architecture-hub';
    const headers = {
      'Authorization': `Bearer ${token}`,
      'Accept': 'application/vnd.github.v3+json',
      'Content-Type': 'application/json'
    };

    // 1. Fetch current data/posts.json
    statusMsg.innerHTML = '<span class="draft-pulse-dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#38bdf8;margin-right:6px"></span>Reading current posts.json...';
    const resJson = await fetch(`https://api.github.com/repos/${repo}/contents/data/posts.json`, { headers });
    if (!resJson.ok) {
      const err = await resJson.json().catch(() => ({}));
      throw new Error(err.message || `Failed to read posts.json (HTTP ${resJson.status}). Check token permissions.`);
    }
    const fileJsonData = await resJson.json();
    const currentJsonStr = decodeURIComponent(escape(atob(fileJsonData.content.replace(/\s/g, ''))));
    const postsList = JSON.parse(currentJsonStr);

    // 2. Prepare published post
    const nextId = `post-${postsList.length + 1}`;
    const publishedPost = { ...post };
    delete publishedPost.draft;
    publishedPost.id = nextId;
    publishedPost.level = publishedPost.level || 'Advanced';
    publishedPost.levelClass = `level-${publishedPost.level.toLowerCase()}`;
    publishedPost.publishedAt = new Date().toISOString().replace('T', ' ').slice(0, 16) + ' UTC';

    postsList.push(publishedPost);

    // 3. Commit data/posts.json
    statusMsg.innerHTML = `<span class="draft-pulse-dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#10b981;margin-right:6px"></span>Committing as ${nextId} to data/posts.json...`;
    const updatedJsonStr = JSON.stringify(postsList, null, 2);
    const updatedJsonBase64 = btoa(unescape(encodeURIComponent(updatedJsonStr)));

    const putJsonRes = await fetch(`https://api.github.com/repos/${repo}/contents/data/posts.json`, {
      method: 'PUT',
      headers,
      body: JSON.stringify({
        message: `Publish dispatch: ${publishedPost.title} [skip ci]`,
        content: updatedJsonBase64,
        sha: fileJsonData.sha,
        branch: 'main'
      })
    });
    if (!putJsonRes.ok) {
      const err = await putJsonRes.json().catch(() => ({}));
      throw new Error(err.message || `Failed to commit data/posts.json (HTTP ${putJsonRes.status})`);
    }

    // 4. Sync data/posts.js
    statusMsg.innerHTML = '<span class="draft-pulse-dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#10b981;margin-right:6px"></span>Syncing data/posts.js...';
    try {
      const resJs = await fetch(`https://api.github.com/repos/${repo}/contents/data/posts.js`, { headers });
      if (resJs.ok) {
        const fileJsData = await resJs.json();
        const updatedJsStr = `// Auto-generated data sync for direct local file:// and offline execution\nwindow.POSTS_DATA = ${updatedJsonStr};\n`;
        const updatedJsBase64 = btoa(unescape(encodeURIComponent(updatedJsStr)));
        await fetch(`https://api.github.com/repos/${repo}/contents/data/posts.js`, {
          method: 'PUT',
          headers,
          body: JSON.stringify({
            message: `Sync data/posts.js: ${publishedPost.title} [skip ci]`,
            content: updatedJsBase64,
            sha: fileJsData.sha,
            branch: 'main'
          })
        });
      }
    } catch {}

    // Success! Update local state
    statusMsg.style.color = '#10b981';
    statusMsg.innerHTML = `<strong>Published successfully as ${nextId}!</strong> GitHub Pages is deploying your new dispatch now.`;

    // Remove draft from local drafts
    try {
      let drafts = JSON.parse(localStorage.getItem('genai_hub_drafts') || '[]');
      drafts = drafts.filter(d => d.id !== post.id && d.title !== post.title);
      localStorage.setItem('genai_hub_drafts', JSON.stringify(drafts));
    } catch {}

    // Clean hash
    if (window.location.hash.startsWith('#draft=')) {
      history.replaceState(null, '', window.location.pathname + `#${nextId}`);
    }

    // Replace in allPosts
    allPosts = allPosts.filter(p => p.id !== post.id);
    allPosts.push(publishedPost);
    currentIndex = allPosts.length - 1;

    updateDraftFilterVisibility();
    renderSidebarList(allPosts);
    renderMobilePills();
    showPost(currentIndex, true);

    showToast(`Published ${nextId} to GitHub Pages!`);
    setTimeout(() => {
      closePublishModal();
    }, 2000);

  } catch (err) {
    statusMsg.style.color = '#f87171';
    statusMsg.innerHTML = `<strong>Error:</strong> ${escapeHtml(err.message)}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

function executePublishLocally() {
  const post = allPosts.find(p => p.id === currentPublishPostId) || allPosts[currentIndex];
  if (!post) return;

  const nextId = `post-${allPosts.filter(p => !p.draft).length + 1}`;
  delete post.draft;
  post.id = nextId;
  post.level = post.level || 'Advanced';
  post.levelClass = `level-${post.level.toLowerCase()}`;
  post.publishedAt = new Date().toISOString().replace('T', ' ').slice(0, 16) + ' UTC';

  // Remove from drafts
  try {
    let drafts = JSON.parse(localStorage.getItem('genai_hub_drafts') || '[]');
    drafts = drafts.filter(d => d.id !== post.id && d.title !== post.title);
    localStorage.setItem('genai_hub_drafts', JSON.stringify(drafts));
  } catch {}

  // Clean URL hash
  if (window.location.hash.startsWith('#draft=')) {
    history.replaceState(null, '', window.location.pathname + `#${nextId}`);
  }

  updateDraftFilterVisibility();
  renderSidebarList(allPosts);
  renderMobilePills();
  showPost(currentIndex, true);
  closePublishModal();
  showToast(`Promoted to active dispatch #${nextId} in browser!`);
}

function copyCliCommand() {
  const code = document.getElementById('cliCommandCode');
  if (!code) return;
  navigator.clipboard.writeText(code.textContent).then(() => {
    showToast('Terminal publish command copied!');
  }).catch(() => {
    prompt('Copy CLI Command:', code.textContent);
  });
}

/**
 * Display Single Post at index
 */
async function showPost(index, shouldScroll = true) {
  if (index < 0 || index >= allPosts.length) return;
  currentIndex = index;
  const post = allPosts[currentIndex];

  const container = document.getElementById('single-post-container');
  if (!container) return;

  const isLatest = (!post.draft && currentIndex === allPosts.length - 1);

  // Render Post HTML
  container.innerHTML = `
    <article id="${post.id}" class="post-card">
      ${post.draft ? `
        <div class="draft-review-banner">
          <div class="draft-banner-content">
            <div class="draft-banner-tag">
              <span class="draft-pulse-dot"></span>
              <strong>DRAFT MODE &bull; READY FOR REVIEW</strong>
            </div>
            <p class="draft-banner-desc">
              Generated from AI Daily research in draft mode for your technical review before publishing.
            </p>
          </div>
          <div class="draft-banner-actions">
            <button class="btn-copy-slack" onclick="copyPostMarkdown('${post.id}')" style="margin:0;font-size:12px;padding:6px 12px">Copy Markdown</button>
            <button class="btn-copy-slack" onclick="copyPostJSON('${post.id}')" style="margin:0;font-size:12px;padding:6px 12px;background:rgba(245,158,11,0.15);border-color:rgba(245,158,11,0.4);color:#fbbf24">Copy Post JSON</button>
            <button class="btn-primary btn-publish-draft" onclick="openPublishModal('${post.id}')" style="margin:0;font-size:12px;padding:6px 14px;background:#10b981;border:none;color:#fff;font-weight:700;display:inline-flex;align-items:center;gap:6px;box-shadow:0 0 12px rgba(16,185,129,0.35);cursor:pointer">
              🚀 Publish Post
            </button>
          </div>
        </div>
      ` : ''}
      <div class="post-header">
        <div class="post-meta">
          <span class="meta-pill meta-level ${post.levelClass || (post.draft ? 'level-draft' : ('level-' + (post.level || 'medium').toLowerCase()))}">${escapeHtml(post.level || (post.draft ? 'Draft' : 'Medium'))}</span>
          ${post.draft ? '<span class="meta-pill meta-draft" style="background:rgba(245,158,11,0.18);color:#fbbf24;border-color:rgba(245,158,11,0.4)">DRAFT REVIEW</span>' : (isLatest ? '<span class="meta-pill meta-latest">LATEST DISPATCH</span>' : '')}
          ${post.publishedAt ? `<span class="meta-pill meta-date">${escapeHtml(post.publishedAt)}</span>` : ''}
          <span class="meta-pill meta-time">${escapeHtml(post.readTime || '8 min read')}</span>
          <span class="meta-pill meta-role">Audience: ${escapeHtml(post.audience || 'Enterprise GenAI Systems Engineers')}</span>
        </div>
        <h1 class="post-title">${escapeHtml(post.title)}</h1>
        <p class="post-lead">${escapeHtml(post.lead)}</p>
        
        <div class="action-bar">
          <button class="btn-copy-slack" onclick="copyPostMarkdown('${post.id}')">
            Copy Post for Slack / Teams / Confluence
          </button>
        </div>
      </div>

      <div class="post-body">
        <!-- Reality Check Stats Box -->
        <div class="stat-callout ${post.stats.type || 'info'}">
          <div class="stat-callout-header">
            <span class="stat-badge ${post.stats.type || 'info'}">${getStatIcon(post.stats.type)}</span>
            <h3 class="stat-heading">${escapeHtml(post.stats.title)}</h3>
          </div>
          <ul class="stat-list">
            ${post.stats.items.map(item => `<li>${item}</li>`).join('')}
          </ul>
        </div>

        <!-- 60-Second Mental Model -->
        <section class="post-section">
          <h2 class="section-title">${escapeHtml(post.mentalModel.title)}</h2>
          <div class="section-prose">${post.mentalModel.text}</div>
        </section>

        <!-- Architecture Diagram -->
        <section class="post-section">
          <h2 class="section-title">Architecture Blueprint &amp; Flow</h2>
          <div class="diagram-wrapper">
            <div class="mermaid">
${post.diagram}
            </div>
            <span class="diagram-caption">${escapeHtml(post.diagramCaption)}</span>
          </div>
        </section>

        <!-- Code Block -->
        <section class="post-section">
          <h2 class="section-title">Production Implementation</h2>
          <div class="code-wrapper">
            <div class="code-header">
              <span class="code-filename">${escapeHtml(post.codeTitle)}</span>
              <button class="btn-copy-code" onclick="copySnippet(this)">Copy</button>
            </div>
            <pre><code>${escapeHtml(post.codeContent)}</code></pre>
          </div>
        </section>

        <!-- Key Takeaways -->
        <section class="post-section">
          <div class="takeaway-box">
            <h2 class="section-title takeaway-title">${escapeHtml(post.takeaway.title)}</h2>
            <ol class="takeaway-list">
              ${post.takeaway.items.map(item => `<li>${item}</li>`).join('')}
            </ol>
            <p class="takeaway-badge">${escapeHtml(post.takeaway.badge)}</p>
          </div>
        </section>
      </div>
    </article>
  `;

  // Compile Mermaid Diagram for this post
  try {
    await mermaid.run({
      nodes: container.querySelectorAll('.mermaid')
    });
  } catch (err) {
    console.warn("Mermaid compile notice:", err);
  }

  // Update UI Navigation States
  updateNavigationState();

  // Update URL hash without reload
  history.replaceState(null, null, `#${post.id}`);

  // Scroll to top of article if user navigated
  if (shouldScroll) {
    const toolbar = document.querySelector('.reader-toolbar-sticky');
    const offset = toolbar ? toolbar.offsetHeight + 40 : 80;
    const top = container.getBoundingClientRect().top + window.pageYOffset - offset;
    window.scrollTo({ top, behavior: 'smooth' });
  }

  // Track active dwell time for LinkedIn-style impression
  startDwellTracker();
}

/**
 * Update Nav State across Toolbar, Sidebar, and Bottom Cards
 */
function updateNavigationState() {
  const total = allPosts.length;
  const post = allPosts[currentIndex];

  // 1. Counter badge & Dropdown
  const counter = document.getElementById('postCounter');
  if (counter) counter.textContent = `Dispatch ${currentIndex + 1} of ${total}`;

  const dropdown = document.getElementById('postDropdown');
  if (dropdown) dropdown.value = currentIndex;

  // 2. Toolbar buttons
  const prevBtn = document.getElementById('prevBtnTop');
  const nextBtn = document.getElementById('nextBtnTop');
  if (prevBtn) prevBtn.disabled = (currentIndex === 0);
  if (nextBtn) nextBtn.disabled = (currentIndex === total - 1);

  // 3. Left Sidebar Active Highlight
  document.querySelectorAll('.sidebar-item').forEach((item) => {
    const itemIndex = parseInt(item.getAttribute('data-index'), 10);
    const isActive = (itemIndex === currentIndex);
    item.classList.toggle('active', isActive);
    if (isActive) {
      item.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  });

  // 4. Mobile Pills Active State
  document.querySelectorAll('#mobileLevelTabs .tab-btn').forEach((btn, idx) => {
    btn.classList.toggle('active', idx === currentIndex);
  });

  // 5. Bottom Next/Prev Navigation Cards
  const prevCard = document.getElementById('footerPrevCard');
  const nextCard = document.getElementById('footerNextCard');
  const prevTitle = document.getElementById('footerPrevTitle');
  const nextTitle = document.getElementById('footerNextTitle');

  if (currentIndex > 0) {
    prevCard.classList.remove('disabled');
    prevTitle.textContent = allPosts[currentIndex - 1].title;
  } else {
    prevCard.classList.add('disabled');
    prevTitle.textContent = "You're at the first dispatch";
  }

  if (currentIndex < total - 1) {
    nextCard.classList.remove('disabled');
    nextTitle.textContent = allPosts[currentIndex + 1].title;
  } else {
    nextCard.classList.add('disabled');
    nextTitle.textContent = "You're at the latest dispatch";
  }
}

/**
 * Render Sidebar Dispatch List
 */
function renderSidebarList(posts) {
  const listContainer = document.getElementById('sidebarList');
  const countBadge = document.getElementById('sidebarPostCount');
  if (!listContainer) return;

  if (countBadge) {
    if (activeDifficultyFilter !== 'all') {
      const label = activeDifficultyFilter.charAt(0).toUpperCase() + activeDifficultyFilter.slice(1);
      countBadge.textContent = `${posts.length} ${label} dispatches`;
    } else {
      countBadge.textContent = `${posts.length} dispatches`;
    }
  }

  if (posts.length === 0) {
    listContainer.innerHTML = `<div style="padding: 16px; color: var(--text-muted); font-size: 13px;">No dispatches found</div>`;
    return;
  }

  listContainer.innerHTML = posts.map((post) => {
    const originalIndex = allPosts.findIndex(p => p.id === post.id);
    const shortLevel = post.draft ? 'Draft' : (post.level || 'Medium');
    const levelClass = post.draft ? 'level-draft' : (post.levelClass || `level-${shortLevel.toLowerCase()}`);
    const isLatest = (!post.draft && originalIndex === allPosts.length - 1);
    return `
      <div class="sidebar-item ${originalIndex === currentIndex ? 'active' : ''}" data-index="${originalIndex}" onclick="showPost(${originalIndex})">
        <div class="sidebar-item-top">
          <span class="sidebar-item-level ${escapeHtml(levelClass)}">${escapeHtml(shortLevel)}</span>
          ${post.draft ? '<span class="sidebar-latest-tag" style="background:#f59e0b;color:#000">DRAFT</span>' : (isLatest ? '<span class="sidebar-latest-tag">LATEST</span>' : '')}
        </div>
        <div class="sidebar-item-title">${escapeHtml(post.title)}</div>
        <div class="sidebar-item-meta">
          <span>${escapeHtml(post.readTime)}</span>
          ${post.publishedAt ? `<span class="sidebar-item-date">${escapeHtml(post.publishedAt)}</span>` : ''}
        </div>
      </div>
    `;
  }).join('');
}

/**
 * Render Mobile / Tablet Level Pills
 */
function renderMobilePills() {
  const container = document.getElementById('mobileLevelTabs');
  if (!container) return;

  container.innerHTML = allPosts.map((post, idx) => {
    const diffLabel = post.level || 'Medium';
    const levelClass = post.levelClass || `level-${diffLabel.toLowerCase()}`;
    return `
      <button class="tab-btn ${idx === currentIndex ? 'active' : ''} ${escapeHtml(levelClass)}" onclick="showPost(${idx})">
        <span class="tab-num">#${idx + 1}</span>
        <span class="tab-label">${escapeHtml(diffLabel)}</span>
      </button>
    `;
  }).join('');
}

/**
 * Initialize Dropdown Menu
 */
function initDropdown() {
  const dropdown = document.getElementById('postDropdown');
  if (!dropdown) return;

  dropdown.innerHTML = allPosts.map((p, idx) => `
    <option value="${idx}">#${idx + 1} [${escapeHtml(p.level || 'Medium')}]: ${escapeHtml(p.title)}</option>
  `).join('');

  dropdown.addEventListener('change', (e) => {
    showPost(parseInt(e.target.value, 10));
  });
}

/**
 * Initialize Toolbar Buttons
 */
function initToolbarButtons() {
  const prevBtn = document.getElementById('prevBtnTop');
  const nextBtn = document.getElementById('nextBtnTop');

  if (prevBtn) {
    prevBtn.addEventListener('click', () => {
      if (currentIndex > 0) showPost(currentIndex - 1);
    });
  }

  if (nextBtn) {
    nextBtn.addEventListener('click', () => {
      if (currentIndex < allPosts.length - 1) showPost(currentIndex + 1);
    });
  }
}

/**
 * Initialize Bottom Navigation Cards
 */
function initBottomCards() {
  const prevCard = document.getElementById('footerPrevCard');
  const nextCard = document.getElementById('footerNextCard');

  if (prevCard) {
    prevCard.addEventListener('click', () => {
      if (currentIndex > 0) showPost(currentIndex - 1);
    });
  }

  if (nextCard) {
    nextCard.addEventListener('click', () => {
      if (currentIndex < allPosts.length - 1) showPost(currentIndex + 1);
    });
  }
}

/**
 * Keyboard Navigation (Left / Right Arrow Keys)
 */
function initKeyboardNav() {
  window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT')) {
      return;
    }

    if (e.key === 'ArrowLeft') {
      if (currentIndex > 0) {
        showPost(currentIndex - 1);
        showToast("← Previous Dispatch");
      }
    } else if (e.key === 'ArrowRight') {
      if (currentIndex < allPosts.length - 1) {
        showPost(currentIndex + 1);
        showToast("Next Dispatch →");
      }
    }
  });
}

/**
 * Sidebar Search & Difficulty Filter
 */
let activeDifficultyFilter = 'all';

function filterSidebar() {
  const searchInput = document.getElementById('searchInput');
  const q = searchInput ? searchInput.value.toLowerCase().trim() : '';

  const filtered = allPosts.filter(p => {
    // Difficulty filter
    if (activeDifficultyFilter !== 'all') {
      if (activeDifficultyFilter === 'draft') {
        if (!p.draft) return false;
      } else {
        if (p.draft) return false;
        const pLevel = (p.level || '').toLowerCase();
        if (pLevel !== activeDifficultyFilter) {
          return false;
        }
      }
    }

    // Text search query
    if (!q) return true;

    return (
      p.title.toLowerCase().includes(q) ||
      p.lead.toLowerCase().includes(q) ||
      (p.level && p.level.toLowerCase().includes(q)) ||
      (p.audience && p.audience.toLowerCase().includes(q)) ||
      (p.mentalModel && p.mentalModel.text.toLowerCase().includes(q))
    );
  });

  renderSidebarList(filtered);
}

function initSidebarSearch() {
  const searchInput = document.getElementById('searchInput');
  if (searchInput) {
    searchInput.addEventListener('input', () => {
      filterSidebar();
    });
  }

  // Bind difficulty filter chips
  document.querySelectorAll('.difficulty-filter-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
      document.querySelectorAll('.difficulty-filter-btn').forEach(b => b.classList.remove('active'));
      e.currentTarget.classList.add('active');
      activeDifficultyFilter = e.currentTarget.getAttribute('data-difficulty') || 'all';
      filterSidebar();
    });
  });
}

function getStatIcon(type) {
  return { danger: 'CRITICAL IMPACT', success: 'BENCHMARK METRIC', warning: 'SYSTEM WARNING' }[type] || 'ENGINEERING DATA';
}

/**
 * Copy Code Snippet
 */
function copySnippet(button) {
  const pre = button.closest('.code-wrapper').querySelector('pre code');
  if (!pre) return;
  
  navigator.clipboard.writeText(pre.innerText).then(() => {
    const originalText = button.innerText;
    button.innerText = 'Copied';
    setTimeout(() => {
      button.innerText = originalText;
    }, 2000);
    showToast("Code snippet copied to clipboard");
  }).catch(err => {
    console.error("Failed to copy snippet: ", err);
  });
}

/**
 * Copy Post for Slack / Teams / Confluence
 */
function copyPostMarkdown(postId) {
  const post = allPosts.find(p => p.id === postId);
  if (!post) return;

  const statsText = post.stats.items.map(i => `• ${stripHtml(i)}`).join('\n');
  const takeawayText = post.takeaway.items.map((it, idx) => `${idx + 1}. ${stripHtml(it)}`).join('\n');

  const markdown = `*GenAI Architectural Dispatch | Difficulty: ${post.level}*
═══════════════════════════════════════════════════════════════
*${post.title}*
${post.publishedAt ? `Published: ${post.publishedAt}\n` : ''}
${post.lead}

*${post.stats.title}*
${statsText}

*${post.mentalModel.title}*
${stripHtml(post.mentalModel.text)}

*PRODUCTION CODE / IMPLEMENTATION:*
\`\`\`
${post.codeContent}
\`\`\`

*${post.takeaway.title}*
${takeawayText}

*Key Takeaway:* ${post.takeaway.badge}
`;

  navigator.clipboard.writeText(markdown).then(() => {
    showToast(`Copied "${post.title.slice(0, 22)}..." ready for Slack/Teams`);
  }).catch(err => {
    console.error("Copy failed: ", err);
  });
}

function stripHtml(html) {
  return (html || '').replace(/<[^>]*>?/gm, '');
}

function escapeHtml(text) {
  return (text || '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' }[c]));
}

/**
 * Theme Manager
 */
function initTheme() {
  const themeToggle = document.getElementById('themeToggle');
  const savedTheme = localStorage.getItem('genai-hub-theme');
  
  if (savedTheme === 'light') {
    document.body.classList.add('light-theme');
  }

  if (themeToggle) {
    themeToggle.addEventListener('click', () => {
      document.body.classList.toggle('light-theme');
      const isLight = document.body.classList.contains('light-theme');
      localStorage.setItem('genai-hub-theme', isLight ? 'light' : 'dark');
      showToast(isLight ? "Switched to Light Theme" : "Switched to Dark Theme");
      showPost(currentIndex, false);
    });
  }
}

/**
 * LinkedIn-Style Dwell Impression Engine
 * Registers an impression ONLY if the user actively keeps the dispatch open
 * and visible for more than 3.5 seconds (3-4 second dwell threshold).
 * Handles tab visibility, window blur/focus, and single-page dispatch navigation.
 */
const DWELL_THRESHOLD_MS = 3500; // 3.5 seconds dwell engagement
let dwellTimer = null;
let dwellStartTime = 0;
let accumulatedDwellMs = 0;
let postImpressionLogged = {};

function initVisitorTracking() {
  startDwellTracker();

  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') {
      resumeDwellTracker();
    } else {
      pauseDwellTracker();
    }
  });

  window.addEventListener('focus', resumeDwellTracker);
  window.addEventListener('blur', pauseDwellTracker);
}

function startDwellTracker() {
  const currentPost = allPosts[currentIndex];
  if (!currentPost) return;
  const postId = currentPost.id;

  clearTimeout(dwellTimer);
  dwellStartTime = (document.visibilityState === 'visible') ? Date.now() : 0;
  accumulatedDwellMs = 0;

  if (postImpressionLogged[postId]) {
    // Already logged for this dispatch in this session; keep the current badge displayed
    return;
  }

  if (document.visibilityState === 'visible') {
    dwellTimer = setTimeout(() => {
      onDwellThresholdReached(postId);
    }, DWELL_THRESHOLD_MS);
  }
}

function pauseDwellTracker() {
  if (dwellStartTime > 0) {
    accumulatedDwellMs += (Date.now() - dwellStartTime);
    dwellStartTime = 0;
  }
  clearTimeout(dwellTimer);
}

function resumeDwellTracker() {
  const currentPost = allPosts[currentIndex];
  if (!currentPost) return;
  const postId = currentPost.id;
  if (postImpressionLogged[postId]) return;

  if (document.visibilityState === 'visible' && dwellStartTime === 0) {
    dwellStartTime = Date.now();
    clearTimeout(dwellTimer);
    const remainingMs = Math.max(150, DWELL_THRESHOLD_MS - accumulatedDwellMs);
    dwellTimer = setTimeout(() => {
      onDwellThresholdReached(postId);
    }, remainingMs);
  }
}

function onDwellThresholdReached(postId) {
  if (postImpressionLogged[postId]) return;
  postImpressionLogged[postId] = true;

  const cacheBuster = Date.now();
  const topImg = document.querySelector('.visitor-counter-img');
  const footerImg = document.querySelector('.footer-visitor-badge');

  const baseEndpoint = 'https://hits.sh/virendrakulkarni-design.github.io/genai-architecture-hub-impressions.svg?label=Impressions&color=10b981';
  const liveUrl = `${baseEndpoint}&_t=${cacheBuster}`;

  if (topImg) {
    topImg.onload = () => {
      const dwellStatus = document.querySelector('.visitor-status-dwell');
      if (dwellStatus) dwellStatus.style.display = 'none';
      topImg.style.display = 'inline-block';
    };
    topImg.src = liveUrl;
  }

  if (footerImg) {
    const footerStatus = document.querySelector('.footer-status-dwell');
    if (footerStatus) footerStatus.style.display = 'none';
    footerImg.style.display = 'inline-block';
    footerImg.src = liveUrl;
  }

  // Visual feedback: Verified pulse animation
  const pulseDot = document.querySelector('.visitor-pulse-dot');
  if (pulseDot) {
    pulseDot.classList.add('verified');
    setTimeout(() => pulseDot.classList.remove('verified'), 1200);
  }

  const badge = document.querySelector('.visitor-tracker-badge');
  if (badge) {
    badge.title = 'Verified Impression: Active reading dwell time exceeded 3.5s (LinkedIn impression model)';
  }
}
