import { useEffect, useState } from "react";
import { Box, Flex, Tabs, Heading, Badge, Text } from "@radix-ui/themes";
import { Chat } from "./Chat";
import { Memories } from "./Memories";
import { healthz, streamEvents, type TraceEvent } from "./api";
import { useTraceStore } from "./trace-store";

export function App() {
  const [tab, setTab] = useState<"chat" | "memories">("chat");
  const [online, setOnline] = useState<boolean | null>(null);
  const ingest = useTraceStore((s) => s.ingest);
  const neuromod = useTraceStore((s) => s.neuromod);

  useEffect(() => {
    let cancelled = false;
    healthz().then((ok) => !cancelled && setOnline(ok));
    const close = streamEvents((ev: TraceEvent) => {
      ingest(ev);
      // Any event arriving means we're connected.
      setOnline(true);
    }, { backfill: 200 });
    return () => {
      cancelled = true;
      close();
    };
  }, [ingest]);

  return (
    <Flex direction="column" className="h-full">
      <Box
        px={{ initial: "3", md: "4" }}
        py="2"
        style={{
          borderBottom: "1px solid var(--gray-5)",
          background: "var(--color-panel-translucent)",
        }}
      >
        <Flex align="center" justify="between" gap="2" wrap="wrap">
          <Flex align="center" gap="2">
            <Heading size="3" weight="medium">naomi</Heading>
            <Text size="1" color="gray" className="hidden sm:inline">
              knowledge engine
            </Text>
          </Flex>
          <Flex align="center" gap="2" wrap="wrap">
            {neuromod && (
              <>
                <Badge size="1" variant="soft" color="iris">
                  {neuromod.mode}
                </Badge>
                <Badge size="1" variant="soft" color="amber">
                  ar {neuromod.arousal.toFixed(2)}
                </Badge>
                <Badge size="1" variant="soft" color="ruby">
                  ctx {(neuromod.context_pressure * 100).toFixed(0)}%
                </Badge>
              </>
            )}
            <Badge size="1" color={online ? "green" : online === false ? "red" : "gray"}>
              {online === null ? "…" : online ? "online" : "offline"}
            </Badge>
          </Flex>
        </Flex>
      </Box>

      <Tabs.Root
        value={tab}
        onValueChange={(v) => setTab(v as "chat" | "memories")}
        className="flex-1 min-h-0 flex flex-col"
      >
        <Box px="4" style={{ borderBottom: "1px solid var(--gray-4)" }}>
          <Tabs.List>
            <Tabs.Trigger value="chat">Chat</Tabs.Trigger>
            <Tabs.Trigger value="memories">Memories</Tabs.Trigger>
          </Tabs.List>
        </Box>

        <Box className="flex-1 min-h-0">
          <Tabs.Content value="chat" className="h-full">
            <Chat />
          </Tabs.Content>
          <Tabs.Content value="memories" className="h-full">
            <Memories />
          </Tabs.Content>
        </Box>
      </Tabs.Root>
    </Flex>
  );
}
