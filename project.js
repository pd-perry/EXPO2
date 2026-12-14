const nav = document.getElementById('nav');
function updateNav() { nav.classList.toggle('scrolled', window.scrollY > 8); }
window.addEventListener('scroll', updateNav, { passive: true });
updateNav();

renderMathInElement(document.querySelector("main"));

const copyBtn = document.getElementById('copy-bibtex');
copyBtn.addEventListener('click', async () => {
  await navigator.clipboard.writeText(document.getElementById('bibtex-code').textContent);
  copyBtn.textContent = 'Copied';
  setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1500);
});
