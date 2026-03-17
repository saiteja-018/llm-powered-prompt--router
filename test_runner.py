from router import PromptRouterService
service = PromptRouterService()
res = service.handle_message('Write python code to compute fibonacci')
print('===')
print('INTENT:', res.intent)
print('CONFIDENCE:', res.confidence)
