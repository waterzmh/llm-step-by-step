package learning.client;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

public final class ChatClient {
    public static void main(String[] args) throws IOException, InterruptedException {
        if (args.length != 4 && (args.length != 5 || !"--stream".equals(args[4]))) {
            throw new IllegalArgumentException("用法：ChatClient <服务地址> <模型名> <提示词> <max_tokens> [--stream]");
        }
        boolean stream = args.length == 5;

        String baseUrl = args[0].replaceFirst("/+$", "");
        String model = args[1];
        String prompt = args[2];
        Integer maxTokens = Integer.valueOf(args[3]);
        if (maxTokens < 1) {
            throw new IllegalArgumentException("max_tokens 必须是正整数");
        }

        ObjectMapper json = new ObjectMapper();
        Map<String, Object> body = new LinkedHashMap<>(Map.of(
                "model", model,
                "messages", List.of(Map.of("role", "user", "content", prompt)),
                "max_tokens", maxTokens
        ));
        if (stream) {
            body.put("stream", true);
        }
        HttpRequest request = HttpRequest.newBuilder(URI.create(baseUrl + "/v1/chat/completions"))
                .header("Content-Type", "application/json")
                .timeout(Duration.ofSeconds(30))
                .POST(HttpRequest.BodyPublishers.ofString(json.writeValueAsString(body), StandardCharsets.UTF_8))
                .build();

        HttpClient client = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(5))
                .build();
        if (stream) {
            streamCompletion(client, request, json);
            return;
        }
        HttpResponse<String> response = client.send(request, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        if (response.statusCode() < 200 || response.statusCode() >= 300) {
            throw new IOException("HTTP " + response.statusCode() + " " + response.body());
        }

        JsonNode choice = json.readTree(response.body()).path("choices").path(0);
        String content = choice.path("message").path("content").textValue();
        String finishReason = choice.path("finish_reason").textValue();
        if (content == null || finishReason == null) {
            throw new IOException("响应缺少 choices[0] 的生成文本或结束原因");
        }

        System.out.println(content);
        System.out.println("finish_reason=" + finishReason);
    }

    private static void streamCompletion(HttpClient client, HttpRequest request, ObjectMapper json)
            throws IOException, InterruptedException {
        HttpResponse<InputStream> response = client.send(request, HttpResponse.BodyHandlers.ofInputStream());
        try (InputStream input = response.body()) {
            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                String errorBody = new String(input.readAllBytes(), StandardCharsets.UTF_8);
                throw new IOException("HTTP " + response.statusCode() + " " + errorBody);
            }
            String contentType = response.headers().firstValue("Content-Type").orElse("");
            if (!contentType.toLowerCase(Locale.ROOT).startsWith("text/event-stream")) {
                throw new IOException("流式响应应为 text/event-stream，实际为：" + contentType);
            }

            BufferedReader reader = new BufferedReader(new InputStreamReader(input, StandardCharsets.UTF_8));
            StringBuilder eventData = new StringBuilder();
            String finishReason = null;
            boolean hasData = false;
            boolean firstLine = true;
            String line;
            while ((line = reader.readLine()) != null) {
                if (firstLine && line.startsWith("\uFEFF")) {
                    line = line.substring(1);
                }
                firstLine = false;
                // 空行结束一帧；多条 data 行之间按 SSE 规则插入换行。
                if (line.isEmpty()) {
                    if (!hasData) {
                        continue;
                    }
                    String data = eventData.toString();
                    eventData.setLength(0);
                    hasData = false;
                    if ("[DONE]".equals(data)) {
                        if (finishReason == null) {
                            throw new IOException("SSE 已收到 [DONE]，但缺少 finish_reason");
                        }
                        System.out.println();
                        System.out.println("finish_reason=" + finishReason);
                        return;
                    }

                    JsonNode chunk = json.readTree(data);
                    if (chunk == null || !chunk.isObject()) {
                        throw new IOException("SSE data 必须是 JSON 对象或 [DONE]");
                    }
                    if (chunk.has("error")) {
                        throw new IOException("SSE 服务错误：" + chunk.get("error"));
                    }
                    JsonNode choices = chunk.get("choices");
                    if (choices == null || !choices.isArray()) {
                        throw new IOException("SSE 响应缺少 choices 数组");
                    }
                    // 某些服务会在最后单独发送 choices=[] 的 usage 帧。
                    if (choices.isEmpty()) {
                        continue;
                    }
                    JsonNode choice = choices.get(0);
                    JsonNode content = choice.path("delta").path("content");
                    if (!content.isMissingNode() && !content.isNull()) {
                        if (!content.isTextual()) {
                            throw new IOException("SSE delta.content 必须是字符串");
                        }
                        System.out.print(content.textValue());
                        System.out.flush();
                    }
                    JsonNode reason = choice.path("finish_reason");
                    if (!reason.isMissingNode() && !reason.isNull()) {
                        if (!reason.isTextual() || reason.textValue().isEmpty()) {
                            throw new IOException("SSE finish_reason 必须是非空字符串");
                        }
                        finishReason = reason.textValue();
                    }
                    continue;
                }

                int colon = line.indexOf(':');
                String field = colon < 0 ? line : line.substring(0, colon);
                if ("data".equals(field)) {
                    String value = colon < 0 ? "" : line.substring(colon + 1);
                    if (value.startsWith(" ")) {
                        value = value.substring(1);
                    }
                    if (hasData) {
                        eventData.append('\n');
                    }
                    eventData.append(value);
                    hasData = true;
                }
            }
            throw new IOException("SSE 流意外提前结束：未收到完整的 [DONE] 结束帧");
        }
    }
}
