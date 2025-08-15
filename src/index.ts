import "dotenv/config";
import { ChromaClient } from "chromadb";
import { DefaultEmbeddingFunction } from "@chroma-core/default-embed";
import Groq from "groq-sdk";
import { ChatGroq } from "@langchain/groq";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";

console.log("Groq API Key starts with:", process.env.GROQ_API_KEY?.slice(0, 7));

// ---------- Initialize Clients ----------
const chroma = new ChromaClient({ path: "http://localhost:8000" });
const embeddingFn = new DefaultEmbeddingFunction();

const groq = new Groq({ apiKey: process.env.GROQ_API_KEY });
const llm = new ChatGroq({
  apiKey: process.env.GROQ_API_KEY!,
  model: "llama-3.3-70b-versatile",
  temperature: 0.9,
});

// ---------- Store Messages in Chroma ----------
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

// ---------- Search for Similar Messages ----------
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

// ---------- Generate Joke Without Repetition ----------
async function getUniqueJoke(
  prompt: string,
  pastJokes: string[]
): Promise<string> {
  const jokePrompt = ChatPromptTemplate.fromMessages([
    [
      "system",
      `You are a witty programming joke generator. 
      Avoid repeating any of these jokes: ${pastJokes.join(" | ")}.
      Each joke must be unique and creative.`,
    ],
    ["user", "{userPrompt}"],
  ]);

  const chain = jokePrompt.pipe(llm).pipe(new StringOutputParser());
  return await chain.invoke({ userPrompt: prompt });
}

// ---------- Main ----------
async function main() {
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

  // Generate unique jokes
  const pastJokes: string[] = [];
  for (let i = 0; i < 3; i++) {
    const prompts = [
      "Tell me a programming joke.",
      "Give me a tech humor piece.",
      "Tell me a funny coding quote.",
    ];
    const joke = await getUniqueJoke(prompts[i % prompts.length], pastJokes);
    pastJokes.push(joke);
    console.log(`Joke ${i + 1}:`, joke);
  }
}

main().catch(console.error);
