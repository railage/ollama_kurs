// Высокопроизводительная нано-сетка без просадки FPS и лагов ввода
const canvas = document.getElementById('cubeCanvas');
const ctx = canvas.getContext('2d');

let width, height;
const cubeSize = 12;
const cubeGap = 6;
const step = cubeSize + cubeGap;
let cols, rows;
let cubes = [];
let ripples = [];

const mouse = {
    x: -1000,
    y: -1000,
    radius: 120
};

let lastFrameTime = 0;
const targetFPS = 30; // Ограничиваем FPS фоновой анимации до 30, чтобы не грузить поток ввода текста
const frameInterval = 1000 / targetFPS;

function initCanvas() {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
    cols = Math.ceil(width / step) + 1;
    rows = Math.ceil(height / step) + 1;
    cubes = [];

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            cubes.push({
                x: c * step,
                y: r * step,
                baseAlpha: Math.random() * 0.04 + 0.015,
                pulseSpeed: 0.005 + Math.random() * 0.01,
                phase: Math.random() * Math.PI * 2
            });
        }
    }
}

window.addEventListener('resize', initCanvas);
window.addEventListener('mousemove', (e) => {
    mouse.x = e.clientX;
    mouse.y = e.clientY;
});
window.addEventListener('mouseleave', () => {
    mouse.x = -1000;
    mouse.y = -1000;
});
window.addEventListener('click', (e) => {
    ripples.push({
        x: e.clientX,
        y: e.clientY,
        radius: 0,
        maxRadius: 300,
        speed: 8,
        alpha: 0.5
    });
});

function draw(currentTime) {
    requestAnimationFrame(draw);

    // Контроль FPS для полной разгрузки клавиатурного ввода
    const elapsed = currentTime - lastFrameTime;
    if (elapsed < frameInterval) return;
    lastFrameTime = currentTime - (elapsed % frameInterval);

    ctx.clearRect(0, 0, width, height);

    const isDark = document.body.classList.contains('dark-theme');
    const now = currentTime * 0.001;

    // Волны
    for (let i = ripples.length - 1; i >= 0; i--) {
        const rp = ripples[i];
        rp.radius += rp.speed;
        rp.alpha *= 0.94;
        if (rp.radius > rp.maxRadius || rp.alpha < 0.02) {
            ripples.splice(i, 1);
        }
    }

    const hasRipples = ripples.length > 0;
    const hasMouse = mouse.x > 0;

    for (let i = 0; i < cubes.length; i++) {
        const cube = cubes[i];
        let alpha = cube.baseAlpha;

        // Взаимодействие с мышью
        if (hasMouse) {
            const dx = (cube.x + cubeSize / 2) - mouse.x;
            const dy = (cube.y + cubeSize / 2) - mouse.y;
            const distSq = dx * dx + dy * dy;
            if (distSq < mouse.radius * mouse.radius) {
                const dist = Math.sqrt(distSq);
                alpha += (1 - dist / mouse.radius) * 0.35;
            }
        }

        // Взаимодействие с волной
        if (hasRipples) {
            for (let j = 0; j < ripples.length; j++) {
                const rp = ripples[j];
                const rdx = (cube.x + cubeSize / 2) - rp.x;
                const rdy = (cube.y + cubeSize / 2) - rp.y;
                const rdist = Math.sqrt(rdx * rdx + rdy * rdy);
                const diff = Math.abs(rdist - rp.radius);
                if (diff < 30) {
                    alpha += (1 - diff / 30) * rp.alpha * 0.5;
                }
            }
        }

        // Рендерим только если есть достаточная яркость
        if (isDark) {
            if (alpha > 0.08) {
                ctx.fillStyle = `rgba(52, 211, 153, ${Math.min(0.85, alpha * 1.6)})`;
                ctx.strokeStyle = `rgba(16, 185, 129, ${Math.min(0.9, alpha * 1.8)})`;
            } else {
                ctx.fillStyle = `rgba(30, 41, 59, ${alpha})`;
                ctx.strokeStyle = `rgba(15, 23, 42, 0.4)`;
            }
        } else {
            ctx.fillStyle = `rgba(15, 23, 42, ${alpha})`;
            ctx.strokeStyle = `rgba(148, 163, 184, ${alpha * 0.5})`;
        }

        ctx.fillRect(cube.x, cube.y, cubeSize, cubeSize);
        ctx.strokeRect(cube.x, cube.y, cubeSize, cubeSize);
    }
}

initCanvas();
requestAnimationFrame(draw);
