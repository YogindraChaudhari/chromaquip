import Groq from "groq-sdk";
import { ChromaClient } from "chromadb";
import { DefaultEmbeddingFunction } from "@chroma-core/default-embed";
import dotenv from "dotenv";

dotenv.config();
console.log("Groq API Key starts with:", process.env.GROQ_API_KEY?.slice(0, 7));

const groq = new Groq({
  apiKey: process.env.GROQ_API_KEY,
});

const chroma = new ChromaClient({
  path: "http://localhost:8000",
});

const embeddingFn = new DefaultEmbeddingFunction();

async function storeMessage(id: string, content: string) {
  const collection = await chroma.getOrCreateCollection({
    name: "chat-history",
  });
  const embedding = await embeddingFn.generate([content]);
  await collection.add({
    ids: [id],
    embeddings: embedding,
    documents: [content],
  });
}

async function searchSimilar(query: string) {
  const collection = await chroma.getOrCreateCollection({
    name: "chat-history",
  });
  const embedding = await embeddingFn.generate([query]);
  const results = await collection.query({
    queryEmbeddings: embedding,
    nResults: 3,
  });
  return results.documents[0];
}

async function getChatResponse(
  prompt: string,
  pastJokes: string[]
): Promise<string> {
  const res = await groq.chat.completions.create({
    model: "llama-3.3-70b-versatile",
    messages: [
      {
        role: "system",
        content: `You are a witty programming joke generator.
Avoid repeating any of these jokes: ${pastJokes.join(" | ")}.
Each joke must be unique and creative.`,
      },
      { role: "user", content: prompt },
    ],
    temperature: 0.9,
    max_tokens: 200,
  });
  return res.choices[0]?.message?.content || "";
}

async function main() {
  // Populate with richer content
  const messages = [
    "Hello, how can I help you today?",
    "Sure, I can book your appointment",
    "The weather is sunny and warm",
    "Your order has been shipped and will arrive tomorrow.",
    "Remember to drink water and take breaks while coding.",
    "We have a meeting scheduled for 3 PM.",
    "Your password has been updated successfully.",
    "The new version of the app includes bug fixes and improvements.",
    "We are experiencing some server downtime, please be patient.",
    "Your subscription has been renewed.",
    "Debugging is like being a detective in a crime movie where you are also the murderer.",
    "Would you like me to turn on dark mode?",
    "System update completed successfully.",
    "Reminder: commit your code before lunch.",
  ];

  for (let i = 0; i < messages.length; i++) {
    await storeMessage(String(i + 1), messages[i]);
  }

  const similar = await searchSimilar("I kept pc on update");
  console.log("Similar messages:", similar);

  // Joke generation without repetition
  const pastJokes: string[] = [];
  for (let i = 0; i < 3; i++) {
    const promptVariations = [
      "Give me a vice idea.",
      "Tell me a cracking joke.",
      "How to brave quote.",
    ];
    const prompt = promptVariations[i % promptVariations.length];
    const joke = await getChatResponse(prompt, pastJokes);
    pastJokes.push(joke);
    console.log(`Joke ${i + 1}:`, joke);
  }
}

main().catch(console.error);
