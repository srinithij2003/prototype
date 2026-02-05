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
let lastDetectionTime = Date.now();
let detectionInterval = 500; // ms
let lastDetectedClass = "";

// Set canvas resolution
function resizeCanvas() {
    overlay.width = webcam.clientWidth;
    overlay.height = webcam.clientHeight;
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

// Detection logic
async function startDetectionLoop() {
    if (!isDetecting) return;

    const canvasTmp = document.createElement('canvas');
    canvasTmp.width = webcam.videoWidth;
    canvasTmp.height = webcam.videoHeight;
    const ctxTmp = canvasTmp.getContext('2d');
    
    while (isDetecting) {
        const startTime = Date.now();
        
        // Capture frame
        ctxTmp.drawImage(webcam, 0, 0);
        const base64Img = canvasTmp.toDataURL('image/jpeg', 0.8);
        
        try {
            const response = await fetch('/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Img })
            });
            const data = await response.json();
            
            updateUI(data);
            drawOverlay(data);
            
            // Calculate FPS and Latency
            const endTime = Date.now();
            const fps = Math.round(1000 / (endTime - startTime));
            fpsDisplay.textContent = `FPS: ${fps}`;
            latencyDisplay.textContent = `Latency: ${data.inference_latency_ms}ms`;
            
        } catch (err) {
            console.error("Detection error:", err);
        }
        
        await new Promise(r => setTimeout(r, detectionInterval));
    }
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
    
    // Fetch and show metadata if class changed
    if (className !== lastDetectedClass && data.confidence > 0.4) {
        lastDetectedClass = className;
        fetchMetadata(className);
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
    
    if (data.bounding_boxes && data.bounding_boxes.length > 0) {
        const box = data.bounding_boxes[0];
        
        // Use full frame or specified coords
        ctx.strokeStyle = '#ffbf00';
        ctx.lineWidth = 4;
        
        if (box.width === "full") {
            // Draw a subtle border around the frame
            ctx.strokeRect(10, 10, overlay.width - 20, overlay.height - 20);
            
            // Add label
            ctx.fillStyle = '#ffbf00';
            ctx.font = 'bold 20px Outfit';
            ctx.fillText(data.predicted_class.replace(/_/g, ' '), 20, 40);
        }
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
            const response = await fetch('/detect', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Img.split(',')[1] })
            });
            const data = await response.json();
            updateUI(data);
        } catch (err) {
            console.error("Upload detection error:", err);
        }
    };
    reader.readAsDataURL(file);
});

// Tab logic
document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
        const tabId = btn.getAttribute('data-tab');
        
        document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
        
        btn.classList.add('active');
        document.getElementById(tabId).classList.add('active');
    });
});

startBtn.addEventListener('click', () => {
    const preview = document.getElementById('img-preview');
    if (preview) preview.remove();
    webcam.style.display = 'block';
    startCamera();
});
stopBtn.addEventListener('click', stopCamera);

window.addEventListener('resize', resizeCanvas);
