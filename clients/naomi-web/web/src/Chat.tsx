import { useEffect, useRef, useState } from "react";
import { Box, Button, Flex, ScrollArea, Text, TextArea } from "@radix-ui/themes";
import { useTraceStore } from "./trace-store";
import type { ChatLine, PlanState } from "./trace-store";
import { submitInput } from "./api";

export function Chat() {
  const chat = useTraceStore((s) => s.chat);
  const plan = useTraceStore((s) => s.plan);
  const addOptimistic = useTraceStore((s) => s.addOptimisticUserChat);
  const markFailed = useTraceStore((s) => s.markChatFailed);

  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  // Auto-stick to bottom on new messages.
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [chat.length]);

  const send = async () => {
    const text = input.trim();
    if (!text || sending) return;
    setSending(true);
    const id = addOptimistic(text);
    setInput("");
    try {
      await submitInput(text);
    } catch (e) {
      console.error("submit failed", e);
      markFailed(id);
    } finally {
      setSending(false);
    }
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void send();
    }
  };

  return (
    <Flex className="h-full min-h-0">
      <Flex direction="column" className="flex-1 min-h-0">
        <Box
          ref={scrollRef}
          className="flex-1 min-h-0 overflow-y-auto"
          px={{ initial: "3", md: "4" }}
          py="3"
        >
          <Flex direction="column" gap="3">
            {chat.length === 0 && (
              <Text size="2" color="gray">
                No messages yet. Type below to start a conversation.
              </Text>
            )}
            {chat.map((line) => (
              <ChatBubble key={line.id} line={line} />
            ))}
          </Flex>
        </Box>
        <Box
          px={{ initial: "2", md: "3" }}
          py="3"
          style={{
            borderTop: "1px solid var(--gray-5)",
            background: "var(--gray-2)",
            paddingBottom: "max(env(safe-area-inset-bottom), 12px)",
          }}
        >
          <Flex gap="2" align="end">
            <Box className="flex-1">
              <TextArea
                placeholder="Message naomi… (Enter to send, Shift+Enter for newline)"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={onKeyDown}
                rows={2}
                disabled={sending}
                size="2"
              />
            </Box>
            <Button onClick={send} disabled={sending || !input.trim()} size="2">
              Send
            </Button>
          </Flex>
        </Box>
      </Flex>

      <PlanSidebar plan={plan} />
    </Flex>
  );
}

function ChatBubble({ line }: { line: ChatLine }) {
  const isUser = line.who === "user";
  return (
    <Flex justify={isUser ? "end" : "start"}>
      <Box
        px="3"
        py="2"
        style={{
          maxWidth: "min(85%, 720px)",
          background: isUser ? "var(--accent-9)" : "var(--gray-3)",
          color: isUser ? "var(--accent-contrast)" : "var(--gray-12)",
          borderRadius: 12,
          opacity: line.pending ? 0.6 : 1,
          border: line.failed ? "1px solid var(--red-9)" : undefined,
          whiteSpace: "pre-wrap",
          wordBreak: "break-word",
        }}
      >
        <Text size="2">{line.text}</Text>
        {(line.failed || line.pending) && (
          <Text size="1" ml="2" color={line.failed ? "ruby" : "gray"}>
            {line.failed ? "failed" : "sending…"}
          </Text>
        )}
      </Box>
    </Flex>
  );
}

function PlanSidebar({ plan }: { plan: PlanState | null }) {
  if (!plan || (!plan.goal && plan.steps?.length === 0)) {
    return null;
  }
  return (
    <Box
      style={{
        width: 280,
        borderLeft: "1px solid var(--gray-5)",
        background: "var(--gray-1)",
      }}
      className="hidden md:block"
    >
      <ScrollArea className="h-full">
        <Box p="3">
          <Text size="1" color="gray" weight="medium">CURRENT GOAL</Text>
          <Box mt="1" mb="3">
            <Text size="2">{plan.goal || "—"}</Text>
          </Box>
          <Text size="1" color="gray" weight="medium">PLAN</Text>
          <Flex direction="column" gap="2" mt="2">
            {(plan.steps ?? []).map((step, i) => (
              <Box
                key={i}
                p="2"
                style={{
                  background: "var(--gray-2)",
                  border: "1px solid var(--gray-4)",
                  borderRadius: 6,
                }}
              >
                <Text size="2" weight="medium">
                  {i + 1}. {step.tool ?? "(no tool)"}
                </Text>
                {step.reason && (
                  <Box mt="1">
                    <Text size="1" color="gray">
                      {step.reason}
                    </Text>
                  </Box>
                )}
              </Box>
            ))}
          </Flex>
        </Box>
      </ScrollArea>
    </Box>
  );
}
