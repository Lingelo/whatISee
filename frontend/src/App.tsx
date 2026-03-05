import { useState } from "react";
import Navbar from "./components/Navbar";
import DetectPage from "./pages/DetectPage";
import ModelsPage from "./pages/ModelsPage";

export default function App() {
  const [activeTab, setActiveTab] = useState("detect");

  return (
    <div className="min-h-screen bg-gray-950">
      <Navbar activeTab={activeTab} onTabChange={setActiveTab} />
      <main>
        {activeTab === "detect" && <DetectPage />}
        {activeTab === "models" && <ModelsPage />}
      </main>
    </div>
  );
}
