Overview

This project implements an intelligent warehouse robotics prototype that integrates:

Computer Vision (OpenCV)

Deep Learning-based Object Classification

Retrieval-Augmented Generation (RAG)

Large Language Model (Groq LLaMA 3.1)

End-to-End System Integration

The system simulates a warehouse robot capable of:

Detecting objects from images

Classifying them into warehouse-relevant categories

Retrieving handling and safety protocols from a knowledge base

Generating context-grounded responses using an LLM

The final system demonstrates a full perception → reasoning → response pipeline.

System Architecture
Input Image
    ↓
OpenCV Detection (Bounding Boxes)
    ↓
ML Classification (ResNet18)
    ↓
RAG Retrieval (FAISS + Embeddings)
    ↓
LLM Grounded Response (Groq LLaMA)
    ↓
Final Intelligent Output


This modular structure ensures scalability and clean separation of components.

 Part 1 – Computer Vision Module
Objective:

Detect warehouse objects and compute:

Bounding boxes

Object dimensions (in pixels)

Center coordinates

Approach:

Edge detection

Contour detection

Bounding box extraction

The system identifies object boundaries and visualizes dimensions directly on the image.

 Part 2 – Machine Learning Model
Objective:

Classify warehouse objects into 3 categories:

Fragile

Heavy

Hazardous

Dataset:

Pascal VOC subset

Objects cropped from bounding boxes

Train/validation split

Model:

ResNet18 (Transfer Learning)

Framework: PyTorch

Loss: CrossEntropyLoss

Optimizer: Adam

Performance:

Validation Accuracy: 88.43%

Hazardous Recall: 94%

Balanced precision and F1-scores across classes

Observations:

Slight confusion between fragile and hazardous

Performance acceptable for safety-oriented robotic prototype

No heavy data augmentation applied

 Part 3 – Retrieval-Augmented Generation (RAG)
Objective:

Build a knowledge-grounded warehouse assistant.

Knowledge Base:

15 warehouse documents

Covers:

Handling procedures

Safety protocols

Equipment specifications

Troubleshooting guides

Architecture:

Document Embedding:

SentenceTransformer (all-MiniLM-L6-v2)

Vector Storage:

FAISS index

Retrieval:

Top-k document search based on semantic similarity

LLM Generation:

Groq API

Model: llama-3.1-8b-instant

Hallucination Control:

LLM instructed to answer using only retrieved context

This ensures context-grounded responses and reduces unsupported generation.

 Part 4 – Full System Integration

The final integrated system performs:

Image classification

User question input

Retrieval of relevant documentation

LLM-generated grounded response

Example Workflow:

Image → classified as: hazardous
User Question → "What precautions are required?"
System → retrieves hazardous protocol
LLM → generates safety-aware response


This demonstrates a full perception-to-reasoning pipeline for warehouse robotics.

 Installation & Setup
1️ Clone Repository
git clone <repository_link>
cd Warehouse-AI detection

2️ Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3️ Install Dependencies
pip install torch torchvision
pip install sentence-transformers faiss-cpu
pip install groq python-dotenv
pip install scikit-learn matplotlib


Or use:

pip install -r requirements.txt

4️ Configure API Key

Create a .env file in project root:

GROQ_API_KEY=your_api_key_here


Do NOT commit .env to version control.

 Running the Modules
Train ML Model
python ml_module/train.py

Validate Model
python ml_module/validate.py

Build RAG Knowledge Base
python RAG_module/build_knowledge_base.py

Run RAG System
python RAG_module/rag_pipeline_groq.py

Run Full Integrated System
python integration_module/integrated_system.py

 Performance Summary
Component	Status
Object Detection	Implemented
Classification Accuracy	88.43%
RAG Retrieval	Functional
LLM Grounding	Operational
Integration	Complete
 Challenges Faced

Restructuring Pascal VOC dataset for classification

Handling Windows path inconsistencies

Groq model deprecation issues

Network-related API permission errors

Ensuring LLM responses remain context-grounded

Each challenge was resolved through modular debugging and systematic validation.

 Conclusion

This project successfully integrates:

Computer Vision

Deep Learning

Semantic Retrieval

Large Language Models

End-to-End System Integration

The system demonstrates how a warehouse robot can perceive, reason, and respond intelligently using modern AI techniques.

 Final Statement

This implementation showcases practical understanding of:

Transfer learning

Vector databases

RAG architecture

LLM grounding

Modular AI system design

It is designed as a scalable foundation for real-world warehouse robotics applications