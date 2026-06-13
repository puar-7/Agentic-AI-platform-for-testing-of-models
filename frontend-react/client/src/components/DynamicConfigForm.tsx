import React, { useMemo, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

interface FormField {
  name: string;
  type: string;
  label: string;
  required: boolean;
  default?: any;
  description?: string;
}

interface DynamicConfigFormProps {
  schema: {
    properties: Record<string, any>;
    required?: string[];
  };
  onSubmit: (config: Record<string, any>) => void;
  loading?: boolean;
}

export default function DynamicConfigForm({
  schema,
  onSubmit,
  loading = false,
}: DynamicConfigFormProps) {
  const [formData, setFormData] = useState<Record<string, any>>({});

  // Parse schema into form fields
  const fields: FormField[] = useMemo(
    () =>
      Object.entries(schema.properties || {}).map(([name, prop]: [string, any]) => {
        const type = prop.type || "string";
        return {
          name,
          type,
          label: prop.title || name.replace(/_/g, " "),
          required: schema.required?.includes(name) || false,
          default: prop.default,
          description: prop.description,
        };
      }),
    [schema]
  );

  // Initialize form with defaults
  React.useEffect(() => {
    const initial: Record<string, any> = {};
    fields.forEach((field) => {
      if (field.default !== undefined) {
        initial[field.name] = field.default;
      }
    });
    setFormData(initial);
  }, [fields]);

  const handleChange = (name: string, value: any) => {
    setFormData((prev) => ({
      ...prev,
      [name]: value,
    }));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();

    // Validate required fields
    for (const field of fields) {
      if (field.required && !formData[field.name]) {
        alert(`${field.label} is required`);
        return;
      }
    }

    onSubmit(formData);
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-4">
      {fields.map((field) => (
        <div key={field.name} className="space-y-2">
          <label className="block text-sm font-medium text-foreground">
            {field.label}
            {field.required && <span className="text-red-600 ml-1">*</span>}
          </label>

          {field.description && (
            <p className="text-xs text-muted-foreground">{field.description}</p>
          )}

          {field.type === "string" && (
            <input
              type="text"
              name={field.name}
              value={formData[field.name] || ""}
              onChange={(e) => handleChange(field.name, e.target.value)}
              placeholder={field.label}
              disabled={loading}
              className="w-full px-3 py-2 rounded-lg border border-input bg-background text-foreground placeholder-muted-foreground disabled:opacity-50"
            />
          )}

          {field.type === "integer" && (
            <input
              type="number"
              name={field.name}
              value={formData[field.name] || ""}
              onChange={(e) =>
                handleChange(field.name, parseInt(e.target.value) || "")
              }
              placeholder={field.label}
              disabled={loading}
              className="w-full px-3 py-2 rounded-lg border border-input bg-background text-foreground placeholder-muted-foreground disabled:opacity-50"
            />
          )}

          {field.type === "number" && (
            <input
              type="number"
              step="0.01"
              name={field.name}
              value={formData[field.name] || ""}
              onChange={(e) =>
                handleChange(field.name, parseFloat(e.target.value) || "")
              }
              placeholder={field.label}
              disabled={loading}
              className="w-full px-3 py-2 rounded-lg border border-input bg-background text-foreground placeholder-muted-foreground disabled:opacity-50"
            />
          )}

          {field.type === "boolean" && (
            <input
              type="checkbox"
              name={field.name}
              checked={formData[field.name] || false}
              onChange={(e) => handleChange(field.name, e.target.checked)}
              disabled={loading}
              className="rounded"
            />
          )}

          {field.type === "array" && (
            <input
              type="text"
              name={field.name}
              value={formData[field.name]?.join(",") || ""}
              onChange={(e) =>
                handleChange(
                  field.name,
                  e.target.value.split(",").map((s) => s.trim())
                )
              }
              placeholder="Enter comma-separated values"
              disabled={loading}
              className="w-full px-3 py-2 rounded-lg border border-input bg-background text-foreground placeholder-muted-foreground disabled:opacity-50"
            />
          )}
        </div>
      ))}

      <Button type="submit" disabled={loading} className="w-full">
        {loading ? "Submitting..." : "Submit Configuration"}
      </Button>
    </form>
  );
}
