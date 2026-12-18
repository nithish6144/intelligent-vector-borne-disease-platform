/*
 * IVDP - YOLO mosquito detection (front end)
 * Works with the existing upload / preview script in mosquito.html.
 * Sends the selected image to POST /api/mosquito/detect and fills the
 * result card.
 */

(function () {

    const form = document.getElementById("mosquitoForm");
    const imageInput = document.getElementById("imageInput");
    const analyzeBtn = form.querySelector(".analyze-btn");

    const placeholder = document.getElementById("resultPlaceholder");
    const content = document.getElementById("resultContent");
    const errorBox = document.getElementById("detectError");

    const resultImage = document.getElementById("resultImage");
    const speciesName = document.getElementById("speciesName");
    const speciesResult = document.getElementById("speciesResult");
    const confidenceResult = document.getElementById("confidenceResult");

    const countResult = document.getElementById("detectionCount");
    const timeResult = document.getElementById("inferenceTime");
    const facts = document.getElementById("speciesFacts");
    const tags = document.getElementById("diseaseTags");
    const list = document.getElementById("detectionList");
    const modelNote = document.getElementById("modelNote");

    const BUTTON_TEXT = analyzeBtn.textContent.trim();


    function show(which) {
        placeholder.style.display = which === "placeholder" ? "flex" : "none";
        content.style.display = which === "result" ? "block" : "none";
        errorBox.style.display = which === "error" ? "flex" : "none";
    }

    function clear(node) {
        while (node.firstChild) {
            node.removeChild(node.firstChild);
        }
    }

    function addFact(label, value) {
        const line = document.createElement("div");
        const b = document.createElement("b");
        b.textContent = label + ": ";
        line.appendChild(b);
        line.appendChild(document.createTextNode(value));
        facts.appendChild(line);
    }

    function showError(message) {
        clear(errorBox);
        const title = document.createElement("strong");
        title.textContent = "Detection unavailable";
        const text = document.createElement("div");
        text.textContent = message;
        errorBox.appendChild(title);
        errorBox.appendChild(text);
        show("error");
    }


    function renderResult(data) {

        clear(facts);
        clear(tags);
        clear(list);

        if (data.annotated_image) {
            resultImage.src = data.annotated_image;
        }

        timeResult.textContent = data.inference_ms + " ms";
        countResult.textContent = data.summary.total;

        modelNote.textContent =
            "Model: " + data.model.file +
            " | confidence threshold: " +
            Math.round(data.model.confidence_threshold * 100) + "%";

        if (!data.mosquito_detected) {
            speciesName.textContent = "No mosquito detected";
            speciesResult.textContent = "None";
            confidenceResult.textContent = "—";
            addFact(
                "Tip",
                "Use a clear, close-up, well-lit photo with the " +
                "mosquito in focus."
            );
            show("result");
            return;
        }

        const p = data.primary;

        speciesName.textContent = p.species;
        speciesResult.textContent = p.species;
        confidenceResult.textContent = p.confidence.toFixed(1) + "%";

        addFact("Genus", p.genus);
        addFact("Biting time", p.biting_time);
        addFact("Typical habitat", p.habitat);

        p.diseases.forEach(function (disease) {
            const tag = document.createElement("span");
            tag.textContent = disease;
            tags.appendChild(tag);
        });

        if (data.detections.length > 1) {
            data.detections.forEach(function (d, i) {
                const row = document.createElement("div");
                row.className = "row";
                const left = document.createElement("span");
                left.textContent = "#" + (i + 1) + "  " + d.species;
                const right = document.createElement("em");
                right.textContent = d.confidence.toFixed(1) + "%";
                row.appendChild(left);
                row.appendChild(right);
                list.appendChild(row);
            });
        }

        show("result");
    }


    // A new image invalidates the previous result.
    imageInput.addEventListener("change", function () {
        show("placeholder");
    });


    form.addEventListener("submit", async function (event) {

        // The page's default behaviour is a plain POST to /mosquito,
        // which only serves GET. Use the JSON API instead.
        event.preventDefault();

        const file = imageInput.files[0];

        if (!file) {
            showError("Please choose a mosquito image first.");
            return;
        }

        const body = new FormData();
        body.append("image", file);

        analyzeBtn.disabled = true;
        analyzeBtn.textContent = "ANALYZING…";

        try {

            const response = await fetch("/api/mosquito/detect", {
                method: "POST",
                body: body
            });

            let data = null;

            try {
                data = await response.json();
            } catch (e) {
                data = null;
            }

            if (!response.ok || !data || !data.success) {
                showError(
                    (data && data.error) ||
                    "The server returned an unexpected response."
                );
                return;
            }

            renderResult(data);

        } catch (error) {

            showError(
                "Could not reach the server. Check your connection " +
                "and try again."
            );

        } finally {

            analyzeBtn.disabled = false;
            analyzeBtn.textContent = BUTTON_TEXT;

        }

    });

})();
