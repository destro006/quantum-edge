import type { Metadata } from "next";
import { TestSimulationWorkspaceView } from "@/components/test/TestSimulationWorkspaceView";

export const metadata: Metadata = {
  title: "QUANTUM EDGE | Test & Simülasyon Kokpiti",
  description:
    "Sıfır riskli canlı parite test işlemleri ($100 sanal bakiye, MT5 lot), 72S oto-sinyal simülatörü ve Walk-Forward strateji laboratuvarı.",
};

export default function TestSimulationPage() {
  return <TestSimulationWorkspaceView />;
}
