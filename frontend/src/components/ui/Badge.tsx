import React from "react";

interface BadgeProps {
  children: React.ReactNode;
  variant?: "neutral" | "danger" | "success" | "warning" | "steam";
  className?: string;
}

export function Badge({ children, variant = "neutral", className = "" }: BadgeProps) {
  const variantStyles = {
    neutral: "bg-paper-2 text-ink-2 border-rule",
    danger: "bg-accent-soft text-accent-ink border-accent",
    success: "bg-sage-soft text-sage-ink border-sage",
    warning: "bg-ochre-soft text-ochre-ink border-ochre",
    steam: "bg-steel-soft text-steel-ink border-steel",
  };

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-[2px] text-xs font-sans font-medium border ${variantStyles[variant]} ${className}`}
    >
      {children}
    </span>
  );
}
