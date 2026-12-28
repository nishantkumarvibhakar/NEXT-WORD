
const express = require("express");
const axios = require("axios");
const cors = require("cors");

const app = express();

app.use(cors());
app.use(express.json());

app.post("/api/predict", async (req, res) => {
    try {
        const { text } = req.body;

        if (!text || !text.trim()) {
            return res.status(400).json({
                error: "Please enter a sentence"
            });
        }

        const response = await axios.post(
            "http://127.0.0.1:5000/predict",
            { text }
        );

        res.json(response.data);

    } catch (error) {
        console.error("ML API Error:", error.message);

        res.status(500).json({
            error: "Prediction service unavailable"
        });
    }
});

app.listen(3000, () => {
    console.log("Node server running on port 3000");
});
