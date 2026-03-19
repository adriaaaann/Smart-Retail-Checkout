# Smart Retail Checkout System

## Overview

This project implements a smart retail checkout system using computer vision and AI. The system detects produce items using an object detection model, calculates pricing based on weight, and generates a natural language cart summary using an LLM.

## Objectives

- Automate produce recognition at checkout
- Reduce manual billing errors
- Provide a user-friendly AI-generated cart summary

## Features

- Real-time object detection using YOLOv8
- Product-to-price mapping using ontology logic
- User input for weight-based pricing
- LLM-powered cart summary generation (Ollama)
- Comparative evaluation using EfficientDet-D0

## Models Used

- **YOLOv8** (Final Model)
- **EfficientDet-D0** (Baseline comparison)

## Tech Stack

- Python
- PyTorch
- Ultralytics YOLOv8
- EfficientDet (effdet)
- OpenCV (for webcam)
- Ollama (LLM integration)
