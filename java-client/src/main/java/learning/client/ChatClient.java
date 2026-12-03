package learning.client;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.List;
import java.util.Map;

public final class ChatClient {
    public static void main(String[] args) throws IOException, InterruptedException {
        if (args.length != 4) {
            throw new IllegalArgumentException("用法：ChatClient <服务地址> <模型名> <提示词> <max_tokens>");
        }

        String baseUrl = args[0].replaceFirst("/+$", "");
        String model = args[1];
        String prompt = args[2];
        Integer maxTokens = Integer.valueOf(args[3]);
        if (maxTokens < 1) {
            throw new IllegalArgumentException("max_tokens 必须是正整数");
        }

        ObjectMapper json = new ObjectMapper();
        Map<String, Object> body = Map.of(
                "model", model,
                "messages", List.of(Map.of("role", "user", "content", prompt)),
                "max_tokens", maxTokens
        );
        HttpRequest request = HttpRequest.newBuilder(URI.create(baseUrl + "/v1/chat/completions"))
                .header("Content-Type", "application/json")
                .timeout(Duration.ofSeconds(30))
                .POST(HttpRequest.BodyPublishers.ofString(json.writeValueAsString(body), StandardCharsets.UTF_8))
                .build();

        HttpClient client = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(Duration.ofSeconds(5))
                .build();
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
}
