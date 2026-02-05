const webcam = document.getElementById('webcam');
const overlay = document.getElementById('overlay');
const ctx = overlay.getContext('2d');
const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');
const imageUpload = document.getElementById('image-upload');

const predictedName = document.getElementById('predicted-name');
const confidenceValue = document.getElementById('confidence-value');
const meterBarFill = document.getElementById('meter-bar-fill');
const topRanks = document.getElementById('top-ranks');
const fpsDisplay = document.getElementById('fps-display');
const latencyDisplay = document.getElementById('latency-display');
const metadataSection = document.getElementById('metadata-section');

let stream = null;
let isDetecting = false;
let lastDetectedClass = "";
let detectionInterval = 500; // ms
let currentCapture = null; // Latest frame
const historyStore = JSON.parse(localStorage.getItem('plantHistory') || '{}');
const clearHistoryBtn = document.getElementById('clear-history-btn');

// Set canvas resolution
function resizeCanvas() {
    const parent = overlay.parentElement;
    overlay.width = parent.clientWidth;
    overlay.height = parent.clientHeight;
}

function updateHistory(className, base64Img) {
    const nowString = new Date().toLocaleTimeString();
    const nowTs = Date.now();
    const COOLDOWN = 5000; // 5s per species

    if (!historyStore[className]) {
        historyStore[className] = {
            count: 1,
            image: base64Img,
            lastSeen: nowString,
            lastUpdateTs: nowTs
        };
        renderHistoryTable();
    } else if (nowTs - historyStore[className].lastUpdateTs > COOLDOWN) {
        historyStore[className].count++;
        historyStore[className].lastSeen = nowString;
        historyStore[className].lastUpdateTs = nowTs;
    }

    localStorage.setItem('plantHistory', JSON.stringify(historyStore));
    renderHistoryTable();
}

function clearHistory() {
    if (confirm("Are you sure you want to clear all detection history?")) {
        for (let key in historyStore) delete historyStore[key];
        localStorage.removeItem('plantHistory');
        renderHistoryTable();
    }
}

function renderHistoryTable() {
    const historyBody = document.getElementById('history-body');
    if (!historyBody) return;

    const entries = Object.entries(historyStore);
    if (entries.length === 0) {
        historyBody.innerHTML = '<tr class="empty-history"><td colspan="4">No historical records available</td></tr>';
        return;
    }

    historyBody.innerHTML = entries.map(([name, data]) => `
        <tr>
            <td><img src="${data.image}" class="history-thumb" alt="${name}"></td>
            <td class="species-cell">${name.replace(/_/g, ' ')}</td>
            <td><span class="count-badge">${data.count}</span></td>
            <td>${data.lastSeen}</td>
        </tr>
    `).join('');
}

// Camera controls
async function startCamera() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: 'environment', width: 640, height: 480 }
        });
        webcam.srcObject = stream;
        isDetecting = true;
        resizeCanvas();
        startDetectionLoop();
        startBtn.disabled = true;
        stopBtn.disabled = false;
    } catch (err) {
        console.error("Error accessing webcam:", err);
        alert("Could not access camera. Please ensure permissions are granted.");
    }
}

function stopCamera() {
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        webcam.srcObject = null;
        isDetecting = false;
        startBtn.disabled = false;
        stopBtn.disabled = true;
        ctx.clearRect(0, 0, overlay.width, overlay.height);
    }
}

// Video metadata readiness
webcam.onloadedmetadata = () => {
    resizeCanvas();
};

// Detection logic
let detectionLoopRunning = false;

async function startDetectionLoop() {
    if (detectionLoopRunning) return;
    detectionLoopRunning = true;

    // Use a persistent temporary canvas for capture
    const canvasTmp = document.createElement('canvas');
    const ctxTmp = canvasTmp.getContext('2d');

    while (isDetecting) {
        // Ensure webcam is actually ready with dimensions
        if (webcam.videoWidth === 0 || webcam.videoHeight === 0) {
            await new Promise(r => setTimeout(r, 100));
            continue;
        }

        // Match dimensions if changed (e.g., first frame)
        if (canvasTmp.width !== webcam.videoWidth) {
            canvasTmp.width = webcam.videoWidth;
            canvasTmp.height = webcam.videoHeight;
        }

        const startTime = Date.now();

        // Capture frame
        ctxTmp.drawImage(webcam, 0, 0);
        const base64Img = canvasTmp.toDataURL('image/jpeg', 0.8);
        currentCapture = base64Img;

        try {
            const response = await fetch('/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Img })
            });

            if (!response.ok) throw new Error("Server responded with error");

            const data = await response.json();

            // Only update if we are still in detecting mode
            if (isDetecting) {
                updateUI(data);
                drawOverlay(data);

                // Calculate FPS and Latency
                const endTime = Date.now();
                const totalTime = endTime - startTime;
                const fps = Math.round(1000 / totalTime);
                fpsDisplay.textContent = `FPS: ${fps}`;
                latencyDisplay.textContent = `Latency: ${data.inference_latency_ms}ms`;
            }

        } catch (err) {
            console.error("Detection error:", err);
            // Throttle on error to avoid spam
            await new Promise(r => setTimeout(r, 1000));
        }

        await new Promise(r => setTimeout(r, detectionInterval));
    }

    detectionLoopRunning = false;
}

function updateUI(data) {
    const className = data.predicted_class;
    const confidence = (data.confidence * 100).toFixed(1);

    predictedName.textContent = className.replace(/_/g, ' ');
    confidenceValue.textContent = `${confidence}%`;
    meterBarFill.style.width = `${confidence}%`;

    // Top-3
    topRanks.innerHTML = '';
    data.top_3_predictions.forEach(pred => {
        const prob = (pred.prob * 100).toFixed(1);
        const item = document.createElement('div');
        item.className = 'rank-item';
        item.innerHTML = `
            <div class="rank-label">${pred.class.replace(/_/g, ' ')}</div>
            <div class="rank-bar-container">
                <div class="rank-bar-fill" style="width: ${prob}%"></div>
            </div>
            <div class="rank-percent">${prob}%</div>
        `;
        topRanks.appendChild(item);
    });

    // Fetch metadata if class changed
    if (className !== lastDetectedClass && data.confidence > 0.2) {
        lastDetectedClass = className;
        fetchMetadata(className);
    }

    // Independent history update (with its own cooldown logic)
    if (data.confidence > 0.2) {
        updateHistory(className, currentCapture || "");
    }
}

async function fetchMetadata(className) {
    try {
        const response = await fetch(`/metadata/${className}`);
        const meta = await response.json();

        document.getElementById('scientific-name').textContent = meta.scientific_name;
        document.getElementById('tamil-name').textContent = meta.tamil_name;
        document.getElementById('meta-veins').textContent = meta.leaf_characteristics.veins;
        document.getElementById('meta-margin').textContent = meta.leaf_characteristics.margin;
        document.getElementById('meta-apex').textContent = meta.leaf_characteristics.apex;
        document.getElementById('meta-petiole').textContent = meta.leaf_characteristics.petiole;

        const usesList = document.getElementById('meta-uses');
        usesList.innerHTML = '';
        meta.medicinal_uses.forEach(use => {
            const li = document.createElement('li');
            li.textContent = use;
            usesList.appendChild(li);
        });

        document.getElementById('meta-safety').textContent = meta.safety_notes;
        metadataSection.classList.remove('hidden');
    } catch (err) {
        console.error("Metadata error:", err);
    }
}

function drawOverlay(data) {
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    if (data.confidence > 0.2) {
        const margin = 40;
        const bracketSize = 30;
        const w = overlay.width;
        const h = overlay.height;

        ctx.strokeStyle = '#2ecc71'; // Detection Green
        ctx.lineWidth = 4;
        ctx.lineCap = 'round';

        // Top-Left
        ctx.beginPath();
        ctx.moveTo(margin, margin + bracketSize);
        ctx.lineTo(margin, margin);
        ctx.lineTo(margin + bracketSize, margin);
        ctx.stroke();

        // Top-Right
        ctx.beginPath();
        ctx.moveTo(w - margin - bracketSize, margin);
        ctx.lineTo(w - margin, margin);
        ctx.lineTo(w - margin, margin + bracketSize);
        ctx.stroke();

        // Bottom-Left
        ctx.beginPath();
        ctx.moveTo(margin, h - margin - bracketSize);
        ctx.lineTo(margin, h - margin);
        ctx.lineTo(margin + bracketSize, h - margin);
        ctx.stroke();

        // Bottom-Right
        ctx.beginPath();
        ctx.moveTo(w - margin - bracketSize, h - margin);
        ctx.lineTo(w - margin, h - margin);
        ctx.lineTo(w - margin, h - margin - bracketSize);
        ctx.stroke();
    }
}

// Upload handling
imageUpload.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    stopCamera();
    const reader = new FileReader();
    reader.onload = async (event) => {
        const base64Img = event.target.result;

        // Show uploaded image in the video element for preview
        webcam.style.display = 'none';
        const imgPreview = document.createElement('img');
        imgPreview.id = 'img-preview';
        imgPreview.src = base64Img;
        imgPreview.style.width = '100%';
        imgPreview.style.height = '100%';
        imgPreview.style.objectFit = 'contain';

        const viewport = webcam.parentNode;
        const oldPreview = document.getElementById('img-preview');
        if (oldPreview) viewport.removeChild(oldPreview);
        viewport.insertBefore(imgPreview, overlay);

        try {
            const base64Stripped = base64Img.split(',')[1];
            currentCapture = base64Img; // Save full data URL for history display
            const response = await fetch('/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Stripped })
            });
            const data = await response.json();
            updateUI(data);
            drawOverlay(data);
        } catch (err) {
            console.error("Upload detection error:", err);
        }
    };
    reader.readAsDataURL(file);
});

// No tab logic needed for new UI

startBtn.addEventListener('click', () => {
    const preview = document.getElementById('img-preview');
    if (preview) preview.remove();
    webcam.style.display = 'block';
    startCamera();
});
stopBtn.addEventListener('click', stopCamera);

window.addEventListener('resize', resizeCanvas);

// Initialize
renderHistoryTable();
if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener('click', clearHistory);
}
