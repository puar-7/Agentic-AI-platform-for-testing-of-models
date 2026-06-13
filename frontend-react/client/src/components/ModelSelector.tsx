import React, { useEffect, useState } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { getJson } from "@/lib/api";

interface Model {
  id: string;
  display_name: string;
  available: boolean;
  description: string;
}

interface ModelSelectorProps {
  value: string;
  onChange: (value: string) => void;
}

export default function ModelSelector({ value, onChange }: ModelSelectorProps) {
  const [models, setModels] = useState<Model[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchModels = async () => {
      try {
        const data = await getJson<{ models: Model[] }>("/models");
        if (data?.models) {
          setModels(data.models);
          // Set first available model as default
          const firstAvailable = data.models.find((m) => m.available);
          if (firstAvailable && !value) {
            onChange(firstAvailable.id);
          }
        }
      } catch (error) {
        console.error("Failed to fetch models:", error);
      } finally {
        setLoading(false);
      }
    };

    fetchModels();
  }, []);

  if (loading) {
    return <div className="text-sm text-muted-foreground">Loading models...</div>;
  }

  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger className="w-64">
        <SelectValue placeholder="Select a model..." />
      </SelectTrigger>
      <SelectContent>
        {models.map((model) => (
          <SelectItem
            key={model.id}
            value={model.id}
            disabled={!model.available}
          >
            <span className="flex items-center gap-2">
              {model.available ? "✓" : "✗"} {model.display_name}
            </span>
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
